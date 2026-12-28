import Foundation

public struct GlimmerAdaptiveDepthThresholds: Sendable, Codable, Equatable {
    public static let standard = GlimmerAdaptiveDepthThresholds()

    public let ewmaAlpha: Double
    public let lowAcceptRate: Double
    public let highAcceptRate: Double
    public let lowAcceptWindows: Int
    public let highAcceptWindows: Int

    enum CodingKeys: String, CodingKey {
        case ewmaAlpha = "ewma_alpha"
        case lowAcceptRate = "low_accept_rate"
        case highAcceptRate = "high_accept_rate"
        case lowAcceptWindows = "low_accept_windows"
        case highAcceptWindows = "high_accept_windows"
    }

    public init(
        ewmaAlpha: Double = 0.35,
        lowAcceptRate: Double = 0.40,
        highAcceptRate: Double = 0.58,
        lowAcceptWindows: Int = 2,
        highAcceptWindows: Int = 2
    ) {
        let safeAlpha = ewmaAlpha.isFinite ? min(max(ewmaAlpha, 0.05), 1.0) : 0.35
        let safeLow = lowAcceptRate.isFinite ? min(max(lowAcceptRate, 0.0), 1.0) : 0.40
        let rawHigh = highAcceptRate.isFinite ? min(max(highAcceptRate, 0.0), 1.0) : 0.58
        self.ewmaAlpha = safeAlpha
        self.lowAcceptRate = safeLow
        self.highAcceptRate = max(safeLow, rawHigh)
        self.lowAcceptWindows = max(1, lowAcceptWindows)
        self.highAcceptWindows = max(1, highAcceptWindows)
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let alpha = try container.decodeIfPresent(Double.self, forKey: .ewmaAlpha) ?? 0.35
        let lowRate = try container.decodeIfPresent(Double.self, forKey: .lowAcceptRate) ?? 0.40
        let highRate = try container.decodeIfPresent(Double.self, forKey: .highAcceptRate) ?? 0.58
        let lowWin = try container.decodeIfPresent(Int.self, forKey: .lowAcceptWindows) ?? 2
        let highWin = try container.decodeIfPresent(Int.self, forKey: .highAcceptWindows) ?? 2
        self.init(
            ewmaAlpha: alpha,
            lowAcceptRate: lowRate,
            highAcceptRate: highRate,
            lowAcceptWindows: lowWin,
            highAcceptWindows: highWin
        )
    }
}

public struct GlimmerAdaptiveDepthPolicyConfig: Sendable, Codable, Equatable {
    public static let defaultDepthLadder = [16, 8, 4]
    public static let standard = GlimmerAdaptiveDepthPolicyConfig()

    public let depthLadder: [Int]
    public let cooldownSteps: Int
    public let probeDepth: Int
    public let thresholds: GlimmerAdaptiveDepthThresholds

    enum CodingKeys: String, CodingKey {
        case depthLadder = "depth_ladder"
        case cooldownSteps = "cooldown_steps"
        case probeDepth = "probe_depth"
        case thresholds
    }

    public var maxDraftBlockLength: Int { depthLadder.first ?? 16 }
    public var minDraftBlockLength: Int { depthLadder.last ?? 4 }

    public init(
        depthLadder: [Int] = GlimmerAdaptiveDepthPolicyConfig.defaultDepthLadder,
        cooldownSteps: Int = 6,
        probeDepth: Int = 4,
        thresholds: GlimmerAdaptiveDepthThresholds = .standard
    ) {
        let sanitized = Array(Set(depthLadder.filter { $0 > 0 })).sorted(by: >)
        let resolvedLadder = sanitized.isEmpty ? Self.defaultDepthLadder : sanitized
        let maxDepth = resolvedLadder.first ?? 16
        let minDepth = resolvedLadder.last ?? 4
        let fallbackProbe = minDepth
        let clampedProbe = probeDepth > 0 ? min(max(probeDepth, 1), maxDepth) : fallbackProbe
        self.depthLadder = resolvedLadder
        self.cooldownSteps = max(1, cooldownSteps)
        self.probeDepth = clampedProbe
        self.thresholds = thresholds
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let ladder = try container.decodeIfPresent([Int].self, forKey: .depthLadder) ?? Self.defaultDepthLadder
        let cooldown = try container.decodeIfPresent(Int.self, forKey: .cooldownSteps) ?? 6
        let probe = try container.decodeIfPresent(Int.self, forKey: .probeDepth) ?? 4
        let limits = try container.decodeIfPresent(GlimmerAdaptiveDepthThresholds.self, forKey: .thresholds) ?? .standard
        self.init(depthLadder: ladder, cooldownSteps: cooldown, probeDepth: probe, thresholds: limits)
    }
}

public enum GlimmerDepthAction: String, Sendable, Codable, Equatable {
    case sustain
    case shrink
    case pause
    case cooldown
    case probe
    case expand
}

public struct GlimmerDepthDecision: Sendable, Codable, Equatable {
    public let draftBlockLength: Int
    public let action: GlimmerDepthAction
    public let ewmaAcceptanceRate: Double
    public let consecutiveLowAcceptWindows: Int
    public let remainingCooldownSteps: Int

    public var shouldSpeculate: Bool { draftBlockLength > 0 }

    enum CodingKeys: String, CodingKey {
        case draftBlockLength = "draft_block_length"
        case action
        case ewmaAcceptanceRate = "ewma_acceptance_rate"
        case consecutiveLowAcceptWindows = "consecutive_low_accept_windows"
        case remainingCooldownSteps = "remaining_cooldown_steps"
    }

    public init(
        draftBlockLength: Int,
        action: GlimmerDepthAction,
        ewmaAcceptanceRate: Double,
        consecutiveLowAcceptWindows: Int,
        remainingCooldownSteps: Int
    ) {
        self.draftBlockLength = max(0, draftBlockLength)
        self.action = action
        self.ewmaAcceptanceRate = ewmaAcceptanceRate.isFinite ? min(max(ewmaAcceptanceRate, 0.0), 1.0) : 0.0
        self.consecutiveLowAcceptWindows = max(0, consecutiveLowAcceptWindows)
        self.remainingCooldownSteps = max(0, remainingCooldownSteps)
    }
}

public struct GlimmerAdaptiveDepthPolicyState: Sendable, Codable, Equatable {
    public let config: GlimmerAdaptiveDepthPolicyConfig
    public private(set) var draftBlockLength: Int
    public private(set) var ewmaAcceptanceRate: Double
    public private(set) var consecutiveLowAcceptWindows: Int
    public private(set) var consecutiveHighAcceptWindows: Int
    public private(set) var remainingCooldownSteps: Int
    public private(set) var observedWindows: Int
    public private(set) var totalProposedTokens: Int
    public private(set) var totalAcceptedTokens: Int
    public private(set) var pauseCount: Int
    public private(set) var probeCount: Int
    private var resetEWMAOnNextWindow: Bool

    enum CodingKeys: String, CodingKey {
        case config
        case draftBlockLength = "draft_block_length"
        case ewmaAcceptanceRate = "ewma_acceptance_rate"
        case consecutiveLowAcceptWindows = "consecutive_low_accept_windows"
        case consecutiveHighAcceptWindows = "consecutive_high_accept_windows"
        case remainingCooldownSteps = "remaining_cooldown_steps"
        case observedWindows = "observed_windows"
        case totalProposedTokens = "total_proposed_tokens"
        case totalAcceptedTokens = "total_accepted_tokens"
        case pauseCount = "pause_count"
        case probeCount = "probe_count"
        case resetEWMAOnNextWindow = "reset_ewma_on_next_window"
    }

    public var isPaused: Bool { draftBlockLength == 0 }
    public var hasObservedWindow: Bool { observedWindows > 0 }

    public var cumulativeAcceptanceRate: Double {
        guard totalProposedTokens > 0 else { return 0.0 }
        let ratio = Double(totalAcceptedTokens) / Double(totalProposedTokens)
        return ratio.isFinite ? min(max(ratio, 0.0), 1.0) : 0.0
    }

    public init(config: GlimmerAdaptiveDepthPolicyConfig = .standard) {
        self.config = config
        self.draftBlockLength = config.maxDraftBlockLength
        self.ewmaAcceptanceRate = 0.0
        self.consecutiveLowAcceptWindows = 0
        self.consecutiveHighAcceptWindows = 0
        self.remainingCooldownSteps = 0
        self.observedWindows = 0
        self.totalProposedTokens = 0
        self.totalAcceptedTokens = 0
        self.pauseCount = 0
        self.probeCount = 0
        self.resetEWMAOnNextWindow = true
    }
}

extension GlimmerAdaptiveDepthPolicyState {
    @discardableResult
    public mutating func recordVerification(proposed: Int, accepted: Int) -> GlimmerDepthDecision {
        let safeProposed = max(0, proposed)
        if draftBlockLength == 0 && safeProposed == 0 {
            return advanceCooldown()
        }
        let safeAccepted = min(max(0, accepted), safeProposed)
        let roundRate = safeProposed > 0 ? Double(safeAccepted) / Double(safeProposed) : 0.0
        totalProposedTokens = Self.saturatingAdd(totalProposedTokens, safeProposed)
        totalAcceptedTokens = Self.saturatingAdd(totalAcceptedTokens, safeAccepted)
        observedWindows = Self.saturatingAdd(observedWindows, 1)
        updateEWMA(roundRate: roundRate)

        if draftBlockLength == 0 {
            return resolveForcedProbeWhilePaused()
        }
        if ewmaAcceptanceRate < config.thresholds.lowAcceptRate {
            let action = applyLowAcceptTransition()
            return makeDecision(action)
        }
        if ewmaAcceptanceRate >= config.thresholds.highAcceptRate {
            let action = applyHighAcceptTransition()
            return makeDecision(action)
        }
        consecutiveLowAcceptWindows = 0
        consecutiveHighAcceptWindows = 0
        return makeDecision(.sustain)
    }

    @discardableResult
    public mutating func recordCooldownStep() -> GlimmerDepthDecision {
        if draftBlockLength == 0 {
            return advanceCooldown()
        }
        return makeDecision(.sustain)
    }

    public func recommendedDraftLength(remainingTokens: Int) -> Int {
        guard draftBlockLength > 0, remainingTokens > 0 else { return 0 }
        return min(draftBlockLength, remainingTokens)
    }

    private mutating func advanceCooldown() -> GlimmerDepthDecision {
        if remainingCooldownSteps > 1 {
            remainingCooldownSteps -= 1
            return makeDecision(.cooldown)
        }
        remainingCooldownSteps = 0
        draftBlockLength = config.probeDepth
        consecutiveLowAcceptWindows = 0
        consecutiveHighAcceptWindows = 0
        resetEWMAOnNextWindow = true
        probeCount = Self.saturatingAdd(probeCount, 1)
        return makeDecision(.probe)
    }

    private mutating func resolveForcedProbeWhilePaused() -> GlimmerDepthDecision {
        if ewmaAcceptanceRate >= config.thresholds.lowAcceptRate {
            remainingCooldownSteps = 0
            draftBlockLength = config.probeDepth
            consecutiveLowAcceptWindows = 0
            consecutiveHighAcceptWindows = ewmaAcceptanceRate >= config.thresholds.highAcceptRate ? 1 : 0
            probeCount = Self.saturatingAdd(probeCount, 1)
            return makeDecision(.probe)
        }
        return makeDecision(.cooldown)
    }

    private mutating func updateEWMA(roundRate: Double) {
        let clampedRate = roundRate.isFinite ? min(max(roundRate, 0.0), 1.0) : 0.0
        if resetEWMAOnNextWindow {
            ewmaAcceptanceRate = clampedRate
            resetEWMAOnNextWindow = false
            return
        }
        let alpha = config.thresholds.ewmaAlpha
        let blended = alpha * clampedRate + (1.0 - alpha) * ewmaAcceptanceRate
        ewmaAcceptanceRate = blended.isFinite ? min(max(blended, 0.0), 1.0) : clampedRate
    }

    private mutating func applyLowAcceptTransition() -> GlimmerDepthAction {
        consecutiveHighAcceptWindows = 0
        consecutiveLowAcceptWindows = Self.saturatingAdd(consecutiveLowAcceptWindows, 1)
        guard consecutiveLowAcceptWindows >= config.thresholds.lowAcceptWindows else {
            return .sustain
        }
        let nextDepth = nextSmallerDepth(from: draftBlockLength)
        if nextDepth == 0 {
            draftBlockLength = 0
            remainingCooldownSteps = config.cooldownSteps
            consecutiveLowAcceptWindows = 0
            pauseCount = Self.saturatingAdd(pauseCount, 1)
            return .pause
        }
        draftBlockLength = nextDepth
        return .shrink
    }

    private mutating func applyHighAcceptTransition() -> GlimmerDepthAction {
        consecutiveLowAcceptWindows = 0
        consecutiveHighAcceptWindows = Self.saturatingAdd(consecutiveHighAcceptWindows, 1)
        guard consecutiveHighAcceptWindows >= config.thresholds.highAcceptWindows else {
            return .sustain
        }
        let nextDepth = nextLargerDepth(from: draftBlockLength)
        guard nextDepth > draftBlockLength else {
            return .sustain
        }
        draftBlockLength = nextDepth
        return .expand
    }

    private func nextSmallerDepth(from current: Int) -> Int {
        for level in config.depthLadder where level < current {
            return level
        }
        return 0
    }

    private func nextLargerDepth(from current: Int) -> Int {
        for level in config.depthLadder.reversed() where level > current {
            return level
        }
        return config.maxDraftBlockLength
    }

    private func makeDecision(_ action: GlimmerDepthAction) -> GlimmerDepthDecision {
        GlimmerDepthDecision(
            draftBlockLength: draftBlockLength,
            action: action,
            ewmaAcceptanceRate: ewmaAcceptanceRate,
            consecutiveLowAcceptWindows: consecutiveLowAcceptWindows,
            remainingCooldownSteps: remainingCooldownSteps
        )
    }

    private static func saturatingAdd(_ lhs: Int, _ rhs: Int) -> Int {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? Int.max : sum
    }
}
