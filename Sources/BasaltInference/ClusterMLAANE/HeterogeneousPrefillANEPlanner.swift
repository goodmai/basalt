import BasaltCore
import Foundation

public enum PrefillExecutionTarget: String, Sendable, Equatable, Codable {
    case metalGPU = "metal_gpu"
    case aneINT8 = "ane_int8"
    case cpuHost = "cpu_host"
    case remoteAccelerator = "remote_accelerator"
}

public enum GDNProjectionKind: String, Sendable, Equatable, Codable, CaseIterable {
    case recurrentQKV = "recurrent_qkv"
    case tokenLocalZGate = "token_local_z_gate"
    case denseMLPGateUp = "dense_mlp_gate_up"
    case denseMLPDown = "dense_mlp_down"
    case attentionQKV = "attention_qkv"
    case outputProjection = "output_projection"
}

public enum ANEDisableReason: String, Sendable, Equatable, Codable {
    case optInNotEnabled = "opt_in_not_enabled"
    case naxHardwarePresent = "nax_hardware_present"
    case multimodalPrefixHit = "multimodal_prefix_hit"
    case canaryFailed = "metalfe_nax_canary_failed"
    case recurrentGDNQKVForbidden = "recurrent_gdn_qkv_forbidden_on_int8_ane"
    case nonEligibleProjection = "non_eligible_projection"
}

public struct ANEPrefillPolicy: Sendable, Equatable, Codable {
    public var optInEnabled: Bool
    public var requireCanaryPass: Bool
    public var allowDenseMLPGateUp: Bool
    public var allowTokenLocalZGate: Bool

    public init(
        optInEnabled: Bool = false,
        requireCanaryPass: Bool = true,
        allowDenseMLPGateUp: Bool = true,
        allowTokenLocalZGate: Bool = true
    ) {
        self.optInEnabled = optInEnabled
        self.requireCanaryPass = requireCanaryPass
        self.allowDenseMLPGateUp = allowDenseMLPGateUp
        self.allowTokenLocalZGate = allowTokenLocalZGate
    }
}

public struct ANERoutingDecision: Sendable, Equatable, Codable {
    public let target: PrefillExecutionTarget
    public let aneEnabled: Bool
    public let disableReason: ANEDisableReason?
    public let useNativeSwiGLUMerge: Bool
    public let preserveCheckpointPrecision: Bool

    public init(
        target: PrefillExecutionTarget,
        aneEnabled: Bool,
        disableReason: ANEDisableReason?,
        useNativeSwiGLUMerge: Bool,
        preserveCheckpointPrecision: Bool
    ) {
        self.target = target
        self.aneEnabled = aneEnabled
        self.disableReason = disableReason
        self.useNativeSwiGLUMerge = useNativeSwiGLUMerge
        self.preserveCheckpointPrecision = preserveCheckpointPrecision
    }
}

public enum HelperAcceleratorKind: String, Sendable, Equatable, Codable {
    case helperMac = "helper_mac"
    case linuxCUDA = "linux_cuda"
}

public struct HeterogeneousHelperNode: Sendable, Equatable, Codable {
    public let nodeId: String
    public let kind: HelperAcceleratorKind
    public let usableMemoryBytes: UInt64
    public let prefillTokensPerSecond: Double
    public let linkBandwidthGbps: Double

    public init(
        nodeId: String,
        kind: HelperAcceleratorKind,
        usableMemoryBytes: UInt64,
        prefillTokensPerSecond: Double,
        linkBandwidthGbps: Double
    ) {
        self.nodeId = nodeId
        self.kind = kind
        self.usableMemoryBytes = usableMemoryBytes
        self.prefillTokensPerSecond = prefillTokensPerSecond
        self.linkBandwidthGbps = linkBandwidthGbps
    }
}

public struct PrefillOffloadPlan: Sendable, Equatable, Codable {
    public let offloadEnabled: Bool
    public let offloadedLayerRange: Range<Int>
    public let localLayerRange: Range<Int>
    public let streamPLEEngramRows: Bool
    public let projectedSpeedup: Double
    public let estimatedTransferMs: Double

    public init(
        offloadEnabled: Bool,
        offloadedLayerRange: Range<Int>,
        localLayerRange: Range<Int>,
        streamPLEEngramRows: Bool,
        projectedSpeedup: Double,
        estimatedTransferMs: Double
    ) {
        self.offloadEnabled = offloadEnabled
        self.offloadedLayerRange = offloadedLayerRange
        self.localLayerRange = localLayerRange
        self.streamPLEEngramRows = streamPLEEngramRows
        self.projectedSpeedup = projectedSpeedup
        self.estimatedTransferMs = estimatedTransferMs
    }
}

public struct ANECalibrationBankState: Sendable, Equatable {
    public private(set) var activeStepId: UInt64
    public private(set) var residentBankBytes: UInt64
    public private(set) var peakBankBytes: UInt64
    public private(set) var evictionCount: Int

    public init() {
        self.activeStepId = 0
        self.residentBankBytes = 0
        self.peakBankBytes = 0
        self.evictionCount = 0
    }

    public mutating func beginTuningStep(stepId: UInt64, bankBytes: UInt64) -> UInt64 {
        let evicted = evictBetweenSteps()
        activeStepId = stepId
        residentBankBytes = bankBytes
        peakBankBytes = max(peakBankBytes, residentBankBytes)
        return evicted
    }

    @discardableResult
    public mutating func evictBetweenSteps() -> UInt64 {
        guard residentBankBytes > 0 else { return 0 }
        let freed = residentBankBytes
        residentBankBytes = 0
        evictionCount += 1
        return freed
    }
}

public struct PrefillCanaryGateResult: Sendable, Equatable {
    public let passed: Bool
    public let metalFEVersion: String
    public let gpuArchitecture: String
    public let hasNAX: Bool
    public let maxAbsDiff: Float
    public let failureReason: String?

    public init(
        passed: Bool,
        metalFEVersion: String,
        gpuArchitecture: String,
        hasNAX: Bool,
        maxAbsDiff: Float,
        failureReason: String?
    ) {
        self.passed = passed
        self.metalFEVersion = metalFEVersion
        self.gpuArchitecture = gpuArchitecture
        self.hasNAX = hasNAX
        self.maxAbsDiff = maxAbsDiff
        self.failureReason = failureReason
    }
}

public struct HeterogeneousPrefillRequest: Sendable, Equatable {
    public let promptLength: Int
    public let totalLayers: Int
    public let localPrefillTPS: Double
    public let hasPLEEngram: Bool
    public let activationBytesPerToken: Int

    public init(
        promptLength: Int,
        totalLayers: Int,
        localPrefillTPS: Double,
        hasPLEEngram: Bool = false,
        activationBytesPerToken: Int = 8192
    ) {
        self.promptLength = promptLength
        self.totalLayers = totalLayers
        self.localPrefillTPS = localPrefillTPS
        self.hasPLEEngram = hasPLEEngram
        self.activationBytesPerToken = activationBytesPerToken
    }
}

public enum HeterogeneousPrefillANEPlanner {
    public static func detectHasNAX(architecture: String) -> Bool {
        let lower = architecture.lowercased()
        if lower.contains("apple10") || lower.contains("m5") {
            return true
        }
        return PrefillAttentionScratch.naxAvailable(architecture: lower)
    }

    public static var currentDeviceHasNAX: Bool {
        PrefillAttentionScratch.deviceHasNAX
    }

    public static func routeProjection(
        kind: GDNProjectionKind,
        policy: ANEPrefillPolicy,
        hasNAX: Bool = currentDeviceHasNAX,
        isMultimodalPrefixHit: Bool = false,
        canaryPassed: Bool = true
    ) -> ANERoutingDecision {
        if !policy.optInEnabled {
            return gpuDecision(reason: .optInNotEnabled)
        }
        if hasNAX {
            return gpuDecision(reason: .naxHardwarePresent)
        }
        if isMultimodalPrefixHit {
            return gpuDecision(reason: .multimodalPrefixHit)
        }
        if policy.requireCanaryPass && !canaryPassed {
            return gpuDecision(reason: .canaryFailed)
        }
        switch kind {
        case .recurrentQKV:
            return gpuDecision(reason: .recurrentGDNQKVForbidden)
        case .tokenLocalZGate:
            guard policy.allowTokenLocalZGate else {
                return gpuDecision(reason: .nonEligibleProjection)
            }
            return ANERoutingDecision(
                target: .aneINT8,
                aneEnabled: true,
                disableReason: nil,
                useNativeSwiGLUMerge: false,
                preserveCheckpointPrecision: false
            )
        case .denseMLPGateUp:
            guard policy.allowDenseMLPGateUp else {
                return gpuDecision(reason: .nonEligibleProjection)
            }
            return ANERoutingDecision(
                target: .aneINT8,
                aneEnabled: true,
                disableReason: nil,
                useNativeSwiGLUMerge: true,
                preserveCheckpointPrecision: false
            )
        case .denseMLPDown, .attentionQKV, .outputProjection:
            return gpuDecision(reason: .nonEligibleProjection)
        }
    }

    public static func planHeterogeneousPrefill(
        _ request: HeterogeneousPrefillRequest,
        helper: HeterogeneousHelperNode?,
        minOffloadPromptTokens: Int = 4096
    ) -> PrefillOffloadPlan {
        let localOnly = PrefillOffloadPlan(
            offloadEnabled: false,
            offloadedLayerRange: 0 ..< 0,
            localLayerRange: 0 ..< max(0, request.totalLayers),
            streamPLEEngramRows: false,
            projectedSpeedup: 1.0,
            estimatedTransferMs: 0.0
        )
        guard let helper,
              request.promptLength >= minOffloadPromptTokens,
              request.totalLayers >= 2,
              request.localPrefillTPS > 0,
              helper.prefillTokensPerSecond > request.localPrefillTPS,
              helper.linkBandwidthGbps > 0
        else {
            return localOnly
        }
        let ratio = helper.prefillTokensPerSecond / (helper.prefillTokensPerSecond + request.localPrefillTPS)
        let splitLayer = max(1, min(request.totalLayers - 1, Int((Double(request.totalLayers) * ratio).rounded())))
        let localTimeMs = (Double(request.promptLength) / request.localPrefillTPS) * 1000.0
        let helperFrac = Double(splitLayer) / Double(request.totalLayers)
        let localFrac = 1.0 - helperFrac
        let transferBytes = Double(request.promptLength * max(1, request.activationBytesPerToken))
        let bytesPerMs = (helper.linkBandwidthGbps * 1_000_000_000.0 / 8.0) / 1000.0
        let transferMs = transferBytes / max(1.0, bytesPerMs)
        let hybridTimeMs = (Double(request.promptLength) * helperFrac / helper.prefillTokensPerSecond) * 1000.0
            + transferMs
            + (Double(request.promptLength) * localFrac / request.localPrefillTPS) * 1000.0
        let speedup = localTimeMs / max(1e-6, hybridTimeMs)
        guard speedup > 1.05 else { return localOnly }
        return PrefillOffloadPlan(
            offloadEnabled: true,
            offloadedLayerRange: 0 ..< splitLayer,
            localLayerRange: splitLayer ..< request.totalLayers,
            streamPLEEngramRows: request.hasPLEEngram,
            projectedSpeedup: speedup,
            estimatedTransferMs: transferMs
        )
    }

    public static func evaluateCanaryGate(
        seed: UInt64 = 1338,
        tolerance: Float = 2e-2,
        overrideResult: MetalFENAXCanaryResult? = nil
    ) -> PrefillCanaryGateResult {
        let result = overrideResult ?? MetalFENAXCanary.run(seed: seed, tolerance: tolerance)
        return PrefillCanaryGateResult(
            passed: result.passed,
            metalFEVersion: result.stamp.metalFEVersion,
            gpuArchitecture: result.stamp.gpuArchitecture,
            hasNAX: detectHasNAX(architecture: result.stamp.gpuArchitecture) || result.stamp.naxHardwareAvailable,
            maxAbsDiff: result.maxAbsDiff,
            failureReason: result.failureReason
        )
    }

    private static func gpuDecision(reason: ANEDisableReason) -> ANERoutingDecision {
        ANERoutingDecision(
            target: .metalGPU,
            aneEnabled: false,
            disableReason: reason,
            useNativeSwiGLUMerge: false,
            preserveCheckpointPrecision: true
        )
    }
}
