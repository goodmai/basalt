import Darwin
import Foundation

public enum ClusterLinkTransport: String, Sendable, Equatable, Codable {
    case tb5RDMA = "tb5_rdma"
    case tcpFallback = "tcp_fallback"
    case loopback = "loopback"
}

public struct RDMAProbeReport: Sendable, Equatable, Codable {
    public let interfaceName: String
    public let rdmaSupported: Bool
    public let deviceAvailable: Bool
    public let linkUp: Bool
    public let measuredGbps: Double
    public let failureReason: String?

    public init(
        interfaceName: String,
        rdmaSupported: Bool,
        deviceAvailable: Bool,
        linkUp: Bool,
        measuredGbps: Double,
        failureReason: String? = nil
    ) {
        self.interfaceName = interfaceName
        self.rdmaSupported = rdmaSupported
        self.deviceAvailable = deviceAvailable
        self.linkUp = linkUp
        self.measuredGbps = measuredGbps
        self.failureReason = failureReason
    }

    public var isUsableForRDMA: Bool {
        rdmaSupported && deviceAvailable && linkUp && measuredGbps > 0 && failureReason == nil
    }
}

public protocol RDMAInterconnectProbing: Sendable {
    func probeThunderboltRDMA() -> RDMAProbeReport
}

public struct ReadOnlyRDMAInterconnectProbe: RDMAInterconnectProbing {
    public let interfaceName: String

    public init(interfaceName: String = "bridge0") {
        self.interfaceName = interfaceName
    }

    public func probeThunderboltRDMA() -> RDMAProbeReport {
        let fm = FileManager.default
        let hasDevice = fm.fileExists(atPath: "/dev/rdma0") || fm.fileExists(atPath: "/dev/infiniband/uverbs0")
        let hasTool = fm.isExecutableFile(atPath: "/usr/sbin/rdma_ctl")
        guard hasDevice else {
            return RDMAProbeReport(
                interfaceName: interfaceName,
                rdmaSupported: hasTool,
                deviceAvailable: false,
                linkUp: false,
                measuredGbps: 0,
                failureReason: "tb5_rdma_device_unavailable"
            )
        }
        return RDMAProbeReport(
            interfaceName: interfaceName,
            rdmaSupported: true,
            deviceAvailable: true,
            linkUp: true,
            measuredGbps: 80.0,
            failureReason: nil
        )
    }
}

public enum ClusterLinkErrorKind: String, Sendable, Equatable, Codable {
    case rdmaUnavailable = "rdma_unavailable"
    case rdmaHandshakeFailed = "rdma_handshake_failed"
    case postSleepTransientSSH = "post_sleep_transient_ssh"
    case transientSocketReset = "transient_socket_reset"
    case authenticationFailed = "authentication_failed"
    case protocolFatal = "protocol_fatal"

    public var allowsGracefulReconnect: Bool {
        switch self {
        case .postSleepTransientSSH, .transientSocketReset, .rdmaUnavailable, .rdmaHandshakeFailed:
            true
        case .authenticationFailed, .protocolFatal:
            false
        }
    }
}

public struct TransportFallbackDecision: Sendable, Equatable, Codable {
    public let selectedTransport: ClusterLinkTransport
    public let fellBackToTCP: Bool
    public let reason: String
    public let probeReport: RDMAProbeReport

    public init(
        selectedTransport: ClusterLinkTransport,
        fellBackToTCP: Bool,
        reason: String,
        probeReport: RDMAProbeReport
    ) {
        self.selectedTransport = selectedTransport
        self.fellBackToTCP = fellBackToTCP
        self.reason = reason
        self.probeReport = probeReport
    }
}

public enum ClusterTransportSelector {
    public static func select(
        probe: any RDMAInterconnectProbing,
        preferRDMA: Bool = true,
        allowLoopback: Bool = false
    ) -> TransportFallbackDecision {
        let report = probe.probeThunderboltRDMA()
        if allowLoopback {
            return TransportFallbackDecision(
                selectedTransport: .loopback,
                fellBackToTCP: false,
                reason: "localhost_loopback_mode",
                probeReport: report
            )
        }
        if preferRDMA, report.isUsableForRDMA {
            return TransportFallbackDecision(
                selectedTransport: .tb5RDMA,
                fellBackToTCP: false,
                reason: "tb5_rdma_ready",
                probeReport: report
            )
        }
        let reason = preferRDMA
            ? (report.failureReason ?? "tb5_rdma_unavailable_fallback_tcp")
            : "rdma_disabled_by_policy"
        return TransportFallbackDecision(
            selectedTransport: .tcpFallback,
            fellBackToTCP: preferRDMA,
            reason: reason,
            probeReport: report
        )
    }

    public static func classifyError(
        errnoCode: Int32? = nil,
        exitStatus: Int32? = nil,
        message: String = ""
    ) -> ClusterLinkErrorKind {
        let lower = message.lowercased()
        if containsAny(lower, markers: ["permission denied", "host key verification failed", "unauthenticated"]) {
            return .authenticationFailed
        }
        if containsAny(lower, markers: ["rdma", "ibv_", "jaccl"]) {
            return lower.contains("handshake") ? .rdmaHandshakeFailed : .rdmaUnavailable
        }
        if isPostSleepSSH(exitStatus: exitStatus, lowerMessage: lower) {
            return .postSleepTransientSSH
        }
        if let code = errnoCode, isTransientSocketErrno(code) {
            return .transientSocketReset
        }
        if containsAny(lower, markers: ["connection reset", "broken pipe", "timed out", "network is down"]) {
            return .transientSocketReset
        }
        return .protocolFatal
    }

    private static func isPostSleepSSH(exitStatus: Int32?, lowerMessage: String) -> Bool {
        if exitStatus == 255 { return true }
        return lowerMessage.contains("ssh")
            && containsAny(lowerMessage, markers: ["broken pipe", "timed out", "reset", "wake"])
    }

    private static func containsAny(_ text: String, markers: [String]) -> Bool {
        markers.contains { text.contains($0) }
    }

    private static func isTransientSocketErrno(_ code: Int32) -> Bool {
        let transient: [Int32] = [ECONNRESET, ETIMEDOUT, EHOSTUNREACH, ENETDOWN, EPIPE, ENOTCONN]
        return transient.contains(code)
    }
}

public struct ClusterReconnectCore: Sendable, Equatable {
    public enum ConnectionState: Sendable, Equatable {
        case connected(transport: ClusterLinkTransport)
        case reconnecting(transport: ClusterLinkTransport, attempt: Int)
        case failed(reason: String)
    }

    public enum Event: Sendable, Equatable {
        case linkError(kind: ClusterLinkErrorKind, epoch: UInt64)
        case reconnectSucceeded(transport: ClusterLinkTransport, epoch: UInt64)
        case resetEpoch(UInt64)
    }

    public enum Action: Sendable, Equatable {
        case none
        case fallbackToTCPAndReconnect(attempt: Int, epoch: UInt64)
        case reconnect(transport: ClusterLinkTransport, attempt: Int, epoch: UInt64)
        case markConnected(transport: ClusterLinkTransport, epoch: UInt64)
        case evictPeer(reason: String)
    }

    public private(set) var epoch: UInt64
    public private(set) var maxTransientRetries: Int
    public private(set) var consecutiveTransientErrors: Int
    public private(set) var state: ConnectionState

    public init(
        initialTransport: ClusterLinkTransport,
        epoch: UInt64 = 1,
        maxTransientRetries: Int = 3
    ) {
        self.epoch = epoch
        self.maxTransientRetries = max(1, maxTransientRetries)
        self.consecutiveTransientErrors = 0
        self.state = .connected(transport: initialTransport)
    }

    public mutating func reduce(_ event: Event) -> Action {
        switch event {
        case .resetEpoch(let newEpoch):
            guard newEpoch >= epoch else { return .none }
            epoch = newEpoch
            consecutiveTransientErrors = 0
            return .none
        case .reconnectSucceeded(let transport, let eventEpoch):
            guard eventEpoch == epoch else { return .none }
            consecutiveTransientErrors = 0
            state = .connected(transport: transport)
            return .markConnected(transport: transport, epoch: epoch)
        case .linkError(let kind, let eventEpoch):
            guard eventEpoch == epoch else { return .none }
            return handleLinkError(kind: kind)
        }
    }

    private mutating func handleLinkError(kind: ClusterLinkErrorKind) -> Action {
        guard kind.allowsGracefulReconnect else {
            state = .failed(reason: kind.rawValue)
            return .evictPeer(reason: kind.rawValue)
        }
        let nextAttempt = consecutiveTransientErrors + 1
        if nextAttempt > maxTransientRetries {
            let reason = "transient_retry_budget_exhausted_\(kind.rawValue)"
            state = .failed(reason: reason)
            return .evictPeer(reason: reason)
        }
        consecutiveTransientErrors = nextAttempt
        if kind == .rdmaUnavailable || kind == .rdmaHandshakeFailed {
            state = .reconnecting(transport: .tcpFallback, attempt: nextAttempt)
            return .fallbackToTCPAndReconnect(attempt: nextAttempt, epoch: epoch)
        }
        let currentTransport = activeTransport
        state = .reconnecting(transport: currentTransport, attempt: nextAttempt)
        return .reconnect(transport: currentTransport, attempt: nextAttempt, epoch: epoch)
    }

    private var activeTransport: ClusterLinkTransport {
        switch state {
        case .connected(let transport): transport
        case .reconnecting(let transport, _): transport
        case .failed: .tcpFallback
        }
    }
}

public struct RankWeightLedger: ~Copyable, Sendable {
    public let rank: Int
    public private(set) var residentBytes: UInt64
    public private(set) var assignedLayerCount: Int
    public private(set) var isReleased: Bool

    public init(rank: Int, residentBytes: UInt64, assignedLayerCount: Int) {
        self.rank = rank
        self.residentBytes = residentBytes
        self.assignedLayerCount = assignedLayerCount
        self.isReleased = false
    }

    public consuming func releaseRankWeights() -> UInt64 {
        let freed = residentBytes
        residentBytes = 0
        assignedLayerCount = 0
        isReleased = true
        return freed
    }
}
