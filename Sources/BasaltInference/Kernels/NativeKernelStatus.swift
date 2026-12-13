import Foundation
import MLX
import Synchronization

public enum NativeKernelFamily: String, CaseIterable, Codable, Hashable, Sendable {
    case fusedSampler = "fused_gpu_sampler"
    case verifyGemm = "verify_gemm"
    case oqA8Prefill = "oq_a8_prefill"
    case moeWeightedSum = "moe_weighted_sum"
    case fusedRMSNormAux = "fused_rmsnorm_aux"
    case naxCanary = "metalfe_nax_canary"
}

public struct NativeKernelStatusEntry: Codable, Equatable, Sendable {
    public let family: NativeKernelFamily
    public let available: Bool
    public let metalActiveHits: UInt64
    public let fallbackHits: UInt64
    public let lastFallbackReason: String?

    public var totalDispatches: UInt64 {
        metalActiveHits &+ fallbackHits
    }

    public var fusionHitRate: Double {
        let total = totalDispatches
        guard total > 0 else { return available ? 1.0 : 0.0 }
        return Double(metalActiveHits) / Double(total)
    }

    public init(
        family: NativeKernelFamily,
        available: Bool,
        metalActiveHits: UInt64,
        fallbackHits: UInt64,
        lastFallbackReason: String?
    ) {
        self.family = family
        self.available = available
        self.metalActiveHits = metalActiveHits
        self.fallbackHits = fallbackHits
        self.lastFallbackReason = lastFallbackReason
    }
}

public struct MetalKernelStatusSnapshot: Codable, Equatable, Sendable {
    public let gpuActive: Bool
    public let entries: [NativeKernelStatusEntry]

    public func entry(for family: NativeKernelFamily) -> NativeKernelStatusEntry? {
        entries.first { $0.family == family }
    }

    public func fusionHitRate(for family: NativeKernelFamily) -> Double {
        entry(for: family)?.fusionHitRate ?? 0.0
    }

    public func allExpectedActive(_ families: [NativeKernelFamily]) -> Bool {
        families.allSatisfy { family in
            guard let item = entry(for: family) else { return false }
            return item.available && item.metalActiveHits > 0 && item.fallbackHits == 0
        }
    }

    public init(gpuActive: Bool, entries: [NativeKernelStatusEntry]) {
        self.gpuActive = gpuActive
        self.entries = entries
    }
}

public enum NativeKernelStatus {
    private struct CounterState: Sendable {
        var metalHits: [NativeKernelFamily: UInt64] = [:]
        var fallbackHits: [NativeKernelFamily: UInt64] = [:]
        var lastReason: [NativeKernelFamily: String] = [:]
    }

    private static let state = Mutex<CounterState>(CounterState())

    public static func recordMetalHit(_ family: NativeKernelFamily) {
        state.withLock { box in
            box.metalHits[family, default: 0] &+= 1
        }
    }

    public static func recordFallback(_ family: NativeKernelFamily, reason: String) {
        state.withLock { box in
            box.fallbackHits[family, default: 0] &+= 1
            box.lastReason[family] = reason
        }
    }

    public static func reset() {
        state.withLock { box in
            box = CounterState()
        }
    }

    public static func snapshot() -> MetalKernelStatusSnapshot {
        let gpuActive = Device.defaultDevice() == .gpu
        let entries = state.withLock { box in
            NativeKernelFamily.allCases.map { family in
                NativeKernelStatusEntry(
                    family: family,
                    available: gpuActive,
                    metalActiveHits: box.metalHits[family, default: 0],
                    fallbackHits: box.fallbackHits[family, default: 0],
                    lastFallbackReason: box.lastReason[family]
                )
            }
        }
        return MetalKernelStatusSnapshot(gpuActive: gpuActive, entries: entries)
    }
}

public func nativeKernelStatus() -> MetalKernelStatusSnapshot {
    NativeKernelStatus.snapshot()
}
