import Foundation

public enum DistributedExecutionMode: Sendable, Equatable, Codable {
    case tensorParallel
    case pipelineFallback(reason: String)

    public var isTensorParallel: Bool {
        if case .tensorParallel = self { return true }
        return false
    }
}

public struct SplitEnginePrecheckResult: Sendable, Equatable, Codable {
    public let mode: DistributedExecutionMode
    public let kernelSelfTestPassed: Bool
    public let peerRoundTripGbps: [String: Double]
    public let inspectedDTypes: [String]
    public let minimumFreeMemoryBytes: Int64

    public init(
        mode: DistributedExecutionMode,
        kernelSelfTestPassed: Bool,
        peerRoundTripGbps: [String: Double],
        inspectedDTypes: [String],
        minimumFreeMemoryBytes: Int64
    ) {
        self.mode = mode
        self.kernelSelfTestPassed = kernelSelfTestPassed
        self.peerRoundTripGbps = peerRoundTripGbps
        self.inspectedDTypes = inspectedDTypes
        self.minimumFreeMemoryBytes = minimumFreeMemoryBytes
    }

    public var summaryLogLine: String {
        switch mode {
        case .tensorParallel:
            return "[split-engine] auto-selected tensor-parallel across \(peerRoundTripGbps.count + 1) node(s)"
        case .pipelineFallback(let reason):
            return "[split-engine] fallback to pipeline split: \(reason)"
        }
    }
}

public struct SplitEngineHardwareNode: Sendable, Equatable {
    public let peerId: String
    public let chipFamily: String
    public let freeMemoryBytes: Int64
    public let naxSupported: Bool

    public init(peerId: String, chipFamily: String, freeMemoryBytes: Int64, naxSupported: Bool) {
        self.peerId = peerId
        self.chipFamily = chipFamily
        self.freeMemoryBytes = freeMemoryBytes
        self.naxSupported = naxSupported
    }
}

public enum SplitEngineAutoSelectPolicy {
    public static let reserveMemoryBytes: Int64 = 700 * 1_048_576
    public static let qualifiedTensorDTypes: Set<String> = [
        "BF16", "F16", "F32", "Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "U4", "U8", "MXFP4", "NVFP4",
    ]

    public static func evaluate(
        nodes: [SplitEngineHardwareNode],
        actualTensorDTypes: [String],
        requiredShardMemoryBytes: Int64,
        kernelSelfTestPassed: Bool,
        peerRoundTripGbps: [String: Double]
    ) -> SplitEnginePrecheckResult {
        let minFree = nodes.map(\.freeMemoryBytes).min() ?? 0
        let normalizedDTypes = Array(Set(actualTensorDTypes.map { $0.uppercased() })).sorted()
        let reason = failureReason(
            nodes: nodes,
            normalizedDTypes: normalizedDTypes,
            minFree: minFree,
            requiredShardMemoryBytes: requiredShardMemoryBytes,
            kernelSelfTestPassed: kernelSelfTestPassed,
            peerRoundTripGbps: peerRoundTripGbps
        )
        let mode: DistributedExecutionMode = reason.map { .pipelineFallback(reason: $0) } ?? .tensorParallel
        return SplitEnginePrecheckResult(
            mode: mode,
            kernelSelfTestPassed: kernelSelfTestPassed,
            peerRoundTripGbps: peerRoundTripGbps,
            inspectedDTypes: normalizedDTypes,
            minimumFreeMemoryBytes: minFree
        )
    }

    private static func failureReason(
        nodes: [SplitEngineHardwareNode],
        normalizedDTypes: [String],
        minFree: Int64,
        requiredShardMemoryBytes: Int64,
        kernelSelfTestPassed: Bool,
        peerRoundTripGbps: [String: Double]
    ) -> String? {
        guard nodes.count >= 2 else { return "requires at least 2 nodes for tensor parallel" }
        guard !normalizedDTypes.isEmpty else { return "no tensor dtypes inspected" }
        if let unsupported = normalizedDTypes.first(where: { !qualifiedTensorDTypes.contains($0) }) {
            return "unqualified tensor dtype '\(unsupported)'"
        }
        let families = Set(nodes.map(\.chipFamily))
        if families.count > 1 {
            return "heterogeneous hardware topology (\(families.sorted().joined(separator: ", ")))"
        }
        if minFree - reserveMemoryBytes < requiredShardMemoryBytes {
            return "insufficient free memory after 700 MiB reserve"
        }
        if !kernelSelfTestPassed {
            return "startup kernel self-test failed"
        }
        if peerRoundTripGbps.values.contains(where: { !$0.isFinite || $0 <= 0 }) {
            return "directed-pair peer round-trip verification failed"
        }
        return nil
    }
}
