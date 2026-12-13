import Foundation
import Metal
import Synchronization

public enum NativeKernelState: String, Sendable, Codable, Equatable {
    case compiled
    case loaded
    case available
    case fallback
    case unavailable
}

public struct NativeKernelEntry: Sendable, Codable, Equatable {
    public var name: String
    public var category: String
    public var state: NativeKernelState
    public var compileCount: UInt64
    public var loadCount: UInt64
    public var hitCount: UInt64
    public var fallbackCount: UInt64
    public var uses64BitOffsets: Bool
    public var lastError: String?

    public init(
        name: String,
        category: String,
        state: NativeKernelState,
        uses64BitOffsets: Bool = true,
        lastError: String? = nil
    ) {
        self.name = name
        self.category = category
        self.state = state
        self.compileCount = 0
        self.loadCount = 0
        self.hitCount = 0
        self.fallbackCount = 0
        self.uses64BitOffsets = uses64BitOffsets
        self.lastError = lastError
    }

    enum CodingKeys: String, CodingKey {
        case name, category, state
        case compileCount = "compile_count"
        case loadCount = "load_count"
        case hitCount = "hit_count"
        case fallbackCount = "fallback_count"
        case uses64BitOffsets = "uses_64bit_offsets"
        case lastError = "last_error"
    }
}

public struct NativeKernelStatusSnapshot: Sendable, Codable, Equatable {
    public let metalBackendActive: Bool
    public let activeBackend: String
    public let deviceName: String
    public let gpuArchitecture: String
    public let fusedSDPAHits: UInt64
    public let unfusedSDPAFallbacks: UInt64
    public let fusedSDPAHitRate: Double
    public let customKernelHits: UInt64
    public let customKernelFallbacks: UInt64
    public let allCriticalKernelsNative: Bool
    public let silentFallbackDetected: Bool
    public let warnings: [String]
    public let kernels: [NativeKernelEntry]

    public func formatLine() -> String {
        let ratePct = String(format: "%.1f%%", fusedSDPAHitRate * 100.0)
        return "NativeKernels: backend=\(activeBackend) (\(deviceName)) "
            + "sdpa_fused=\(fusedSDPAHits) unfused=\(unfusedSDPAFallbacks) (\(ratePct)) "
            + "custom_hits=\(customKernelHits) fallbacks=\(customKernelFallbacks) "
            + "silent_fallback=\(silentFallbackDetected)"
    }

    enum CodingKeys: String, CodingKey {
        case metalBackendActive = "metal_backend_active"
        case activeBackend = "active_backend"
        case deviceName = "device_name"
        case gpuArchitecture = "gpu_architecture"
        case fusedSDPAHits = "fused_sdpa_hits"
        case unfusedSDPAFallbacks = "unfused_sdpa_fallbacks"
        case fusedSDPAHitRate = "fused_sdpa_hit_rate"
        case customKernelHits = "custom_kernel_hits"
        case customKernelFallbacks = "custom_kernel_fallbacks"
        case allCriticalKernelsNative = "all_critical_kernels_native"
        case silentFallbackDetected = "silent_fallback_detected"
        case warnings, kernels
    }
}

public final class NativeKernelStatusRegistry: Sendable {
    private struct State: Sendable {
        var metalBackendActive: Bool
        var deviceName: String
        var gpuArchitecture: String
        var fusedSDPAHits: UInt64 = 0
        var unfusedSDPAFallbacks: UInt64 = 0
        var lastSDPAFallbackReason: String?
        var kernels: [String: NativeKernelEntry] = [:]
    }

    public static let shared = NativeKernelStatusRegistry()

    private let mutex: Synchronization::Mutex<State>

    public init() {
        let detected = Self.detectMetalHardware()
        mutex = Synchronization::Mutex(
            State(
                metalBackendActive: detected.active,
                deviceName: detected.deviceName,
                gpuArchitecture: detected.architecture
            )
        )
    }

    public func setBackend(metalActive: Bool, deviceName: String, gpuArchitecture: String) {
        mutex.withLock { state in
            state.metalBackendActive = metalActive
            state.deviceName = deviceName
            state.gpuArchitecture = gpuArchitecture
        }
    }

    public func recordKernelCompile(_ name: String, category: String, uses64BitOffsets: Bool = true) {
        mutex.withLock { state in
            var entry = state.kernels[name] ?? NativeKernelEntry(
                name: name, category: category, state: .compiled, uses64BitOffsets: uses64BitOffsets
            )
            entry.category = category
            entry.compileCount &+= 1
            entry.uses64BitOffsets = entry.uses64BitOffsets && uses64BitOffsets
            if entry.state != .loaded { entry.state = .compiled }
            state.kernels[name] = entry
        }
    }

    public func recordKernelLoad(_ name: String, category: String, uses64BitOffsets: Bool = true) {
        mutex.withLock { state in
            var entry = state.kernels[name] ?? NativeKernelEntry(
                name: name, category: category, state: .loaded, uses64BitOffsets: uses64BitOffsets
            )
            entry.category = category
            entry.loadCount &+= 1
            entry.uses64BitOffsets = entry.uses64BitOffsets && uses64BitOffsets
            entry.state = .loaded
            state.kernels[name] = entry
        }
    }

    public func recordKernelHit(_ name: String, category: String, uses64BitOffsets: Bool = true) {
        mutex.withLock { state in
            var entry = state.kernels[name] ?? NativeKernelEntry(
                name: name, category: category, state: .loaded, uses64BitOffsets: uses64BitOffsets
            )
            entry.category = category
            entry.hitCount &+= 1
            entry.uses64BitOffsets = entry.uses64BitOffsets && uses64BitOffsets
            if entry.state == .available || entry.state == .compiled {
                entry.state = .loaded
            }
            state.kernels[name] = entry
        }
    }

    public func recordKernelFallback(_ name: String, category: String, reason: String? = nil) {
        mutex.withLock { state in
            var entry = state.kernels[name] ?? NativeKernelEntry(
                name: name, category: category, state: .fallback, uses64BitOffsets: true
            )
            entry.category = category
            entry.fallbackCount &+= 1
            entry.state = .fallback
            entry.lastError = reason
            state.kernels[name] = entry
        }
    }

    public func recordFusedSDPAHit() {
        mutex.withLock { state in
            state.fusedSDPAHits &+= 1
        }
    }

    public func recordUnfusedSDPAFallback(reason: String? = nil) {
        mutex.withLock { state in
            state.unfusedSDPAFallbacks &+= 1
            state.lastSDPAFallbackReason = reason
        }
    }

    public func reset() {
        let detected = Self.detectMetalHardware()
        mutex.withLock { state in
            state = State(
                metalBackendActive: detected.active,
                deviceName: detected.deviceName,
                gpuArchitecture: detected.architecture
            )
        }
    }

    public func snapshot() -> NativeKernelStatusSnapshot {
        mutex.withLock { state in
            let ordered = state.kernels.values.sorted { $0.name < $1.name }
            let customHits = ordered.reduce(UInt64(0)) { $0 &+ $1.hitCount }
            let customFallbacks = ordered.reduce(UInt64(0)) { $0 &+ $1.fallbackCount }
            let totalSDPA = state.fusedSDPAHits &+ state.unfusedSDPAFallbacks
            let sdpaRate = totalSDPA > 0 ? Double(state.fusedSDPAHits) / Double(totalSDPA) : 1.0
            let warnings = Self.collectWarnings(state: state, ordered: ordered)
            let silentFallback = !state.metalBackendActive || state.unfusedSDPAFallbacks > 0 || customFallbacks > 0
            let allNative = state.metalBackendActive
                && state.unfusedSDPAFallbacks == 0
                && ordered.allSatisfy(Self.isKernelNative)
            return NativeKernelStatusSnapshot(
                metalBackendActive: state.metalBackendActive,
                activeBackend: state.metalBackendActive ? "metal_gpu" : "cpu_fallback",
                deviceName: state.deviceName,
                gpuArchitecture: state.gpuArchitecture,
                fusedSDPAHits: state.fusedSDPAHits,
                unfusedSDPAFallbacks: state.unfusedSDPAFallbacks,
                fusedSDPAHitRate: sdpaRate,
                customKernelHits: customHits,
                customKernelFallbacks: customFallbacks,
                allCriticalKernelsNative: allNative,
                silentFallbackDetected: silentFallback,
                warnings: warnings,
                kernels: ordered
            )
        }
    }

    private static func isKernelNative(_ entry: NativeKernelEntry) -> Bool {
        entry.fallbackCount == 0 && entry.state != .fallback && entry.state != .unavailable && entry.uses64BitOffsets
    }

    private static func collectWarnings(state: State, ordered: [NativeKernelEntry]) -> [String] {
        var warnings: [String] = []
        if !state.metalBackendActive {
            warnings.append("Metal GPU backend inactive: running on CPU fallback")
        }
        if state.unfusedSDPAFallbacks > 0 {
            let detail = state.lastSDPAFallbackReason.map { " (\($0))" } ?? ""
            warnings.append("Unfused SDPA fallback recorded \(state.unfusedSDPAFallbacks) time(s)\(detail)")
        }
        for kernel in ordered {
            if kernel.fallbackCount > 0 {
                warnings.append("Kernel \(kernel.name) fell back \(kernel.fallbackCount) time(s)")
            }
            if !kernel.uses64BitOffsets {
                warnings.append("Kernel \(kernel.name) lacks 64-bit byte offsets")
            }
        }
        return warnings
    }

    private static func detectMetalHardware() -> (active: Bool, deviceName: String, architecture: String) {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return (false, "CPU", "cpu")
        }
        return (true, device.name, device.architecture.name)
    }
}

public func native_kernel_status(registry: NativeKernelStatusRegistry = .shared) -> NativeKernelStatusSnapshot {
    registry.snapshot()
}
