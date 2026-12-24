import Foundation

public struct RetryPolicy: Sendable, Codable, Equatable {
    public let maxAttempts: Int
    public let baseDelayMs: UInt64
    public let maxDelayMs: UInt64
    public let jitterFraction: Double

    public init(
        maxAttempts: Int = 4,
        baseDelayMs: UInt64 = 250,
        maxDelayMs: UInt64 = 10_000,
        jitterFraction: Double = 0.2
    ) throws(ColabTrainerError) {
        guard (1 ... 20).contains(maxAttempts) else {
            throw .invalidConfiguration("maxAttempts must be in 1...20")
        }
        guard baseDelayMs >= 1, maxDelayMs >= baseDelayMs, maxDelayMs <= 300_000 else {
            throw .invalidConfiguration("retry delay bounds invalid")
        }
        guard jitterFraction.isFinite, (0.0 ... 0.5).contains(jitterFraction) else {
            throw .invalidConfiguration("jitterFraction must be in 0...0.5")
        }
        self.maxAttempts = maxAttempts
        self.baseDelayMs = baseDelayMs
        self.maxDelayMs = maxDelayMs
        self.jitterFraction = jitterFraction
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let maxAttempts = try c.decodeIfPresent(Int.self, forKey: .maxAttempts) ?? 4
        let baseDelayMs = try c.decodeIfPresent(UInt64.self, forKey: .baseDelayMs) ?? 250
        let maxDelayMs = try c.decodeIfPresent(UInt64.self, forKey: .maxDelayMs) ?? 10_000
        let jitterFraction = try c.decodeIfPresent(Double.self, forKey: .jitterFraction) ?? 0.2
        try self.init(maxAttempts: maxAttempts, baseDelayMs: baseDelayMs, maxDelayMs: maxDelayMs, jitterFraction: jitterFraction)
    }

    public func delayMilliseconds(attempt: Int, seed: UInt64) -> UInt64 {
        guard attempt >= 1 else { return baseDelayMs }
        var delay = baseDelayMs
        let shifts = min(attempt - 1, 30)
        for _ in 0 ..< shifts {
            let (doubled, overflow) = delay.multipliedReportingOverflow(by: 2)
            if overflow || doubled >= maxDelayMs { delay = maxDelayMs; break }
            delay = doubled
        }
        guard jitterFraction > 0.0 else { return min(delay, maxDelayMs) }
        var hash = seed ^ (UInt64(attempt) &* 0x9E37_79B9_7F4A_7C15)
        hash = (hash ^ (hash >> 30)) &* 0xBF58_476D_1CE4_E5B9
        hash = (hash ^ (hash >> 27)) &* 0x94D0_49BB_1331_11EB
        let unit = Double(hash & 0xFFFF_FFFF) / Double(0x1_0000_0000 as UInt64)
        let scaled = Double(delay) * (1.0 - jitterFraction + 2.0 * jitterFraction * unit)
        let bounded = scaled.isFinite ? min(Double(maxDelayMs), max(1.0, scaled.rounded())) : Double(maxDelayMs)
        return UInt64(bounded)
    }
}

public enum CircuitPhase: String, Sendable, Codable, Equatable {
    case closed
    case open
    case halfOpen
}

public struct CircuitBreakerState: Sendable, Codable, Equatable {
    public private(set) var phase: CircuitPhase
    public private(set) var consecutiveFailures: Int
    public private(set) var openedAtSeconds: Double?
    public let failureThreshold: Int
    public let cooldownSeconds: Double

    public init(failureThreshold: Int = 3, cooldownSeconds: Double = 30.0) throws(ColabTrainerError) {
        guard (1 ... 100).contains(failureThreshold) else {
            throw .invalidConfiguration("failureThreshold must be in 1...100")
        }
        guard cooldownSeconds.isFinite, (1.0 ... 3_600.0).contains(cooldownSeconds) else {
            throw .invalidConfiguration("cooldownSeconds must be in 1...3600")
        }
        self.phase = .closed
        self.consecutiveFailures = 0
        self.openedAtSeconds = nil
        self.failureThreshold = failureThreshold
        self.cooldownSeconds = cooldownSeconds
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            failureThreshold: try c.decodeIfPresent(Int.self, forKey: .failureThreshold) ?? 3,
            cooldownSeconds: try c.decodeIfPresent(Double.self, forKey: .cooldownSeconds) ?? 30.0
        )
        self.phase = try c.decodeIfPresent(CircuitPhase.self, forKey: .phase) ?? .closed
        self.consecutiveFailures = max(0, try c.decodeIfPresent(Int.self, forKey: .consecutiveFailures) ?? 0)
        self.openedAtSeconds = try c.decodeIfPresent(Double.self, forKey: .openedAtSeconds)
    }

    public mutating func allowRequest(nowSeconds: Double) -> Bool {
        switch phase {
        case .closed:
            return true
        case .open:
            guard let openedAtSeconds, nowSeconds - openedAtSeconds >= cooldownSeconds else { return false }
            phase = .halfOpen
            return true
        case .halfOpen:
            return true
        }
    }

    public mutating func recordSuccess() {
        phase = .closed
        consecutiveFailures = 0
        openedAtSeconds = nil
    }

    public mutating func recordFailure(nowSeconds: Double) {
        let (next, overflow) = consecutiveFailures.addingReportingOverflow(1)
        consecutiveFailures = overflow ? Int.max : next
        if phase == .halfOpen || consecutiveFailures >= failureThreshold {
            phase = .open
            openedAtSeconds = nowSeconds
        }
    }
}

public enum RecoveryAction: String, Sendable, Codable, Equatable {
    case continueRun
    case reduceLRAndRollback
    case checkpointAndPause
    case abortFatal
}

public struct WatchdogVerdict: Sendable, Codable, Equatable {
    public let action: RecoveryAction
    public let reason: String

    public init(action: RecoveryAction, reason: String) {
        self.action = action
        self.reason = reason
    }
}

public struct NumericalWatchdog: Sendable, Equatable {
    public let thresholds: WatchdogThresholds
    public private(set) var bestLoss: Double?
    public private(set) var consecutiveInstabilities: Int = 0

    public init(thresholds: WatchdogThresholds) {
        self.thresholds = thresholds
    }

    public mutating func restoreBestLoss(_ value: Double?) {
        bestLoss = value
    }

    public mutating func evaluate(
        loss: Double,
        gradNorm: Double,
        resources: ResourceSnapshot?,
        remainingDeadlineSeconds: Double?
    ) -> WatchdogVerdict {
        if let remainingDeadlineSeconds, remainingDeadlineSeconds <= thresholds.deadlineReserveSeconds {
            return WatchdogVerdict(action: .checkpointAndPause, reason: "colab deadline reserve reached")
        }
        if let resources {
            if let freeGB = resources.freeDiskGB, freeGB < thresholds.minFreeDiskGB {
                return WatchdogVerdict(action: .checkpointAndPause, reason: "free disk \(freeGB) GB below threshold")
            }
            if let tempC = resources.gpuTempC, tempC >= thresholds.maxTemperatureC {
                return WatchdogVerdict(action: .checkpointAndPause, reason: "gpu temperature \(tempC) C above limit")
            }
        }
        guard loss.isFinite, gradNorm.isFinite, loss >= 0.0, gradNorm >= 0.0 else {
            return escalate(reason: "non-finite loss or gradNorm")
        }
        if gradNorm > thresholds.maxGradNorm {
            return escalate(reason: "gradNorm \(gradNorm) exceeded \(thresholds.maxGradNorm)")
        }
        if let best = bestLoss, best > 0.0, loss > best * thresholds.maxLossSpikeRatio {
            return escalate(reason: "loss spike \(loss) vs best \(best)")
        }
        consecutiveInstabilities = 0
        if bestLoss == nil || loss < (bestLoss ?? .infinity) {
            bestLoss = loss
        }
        return WatchdogVerdict(action: .continueRun, reason: "healthy")
    }

    private mutating func escalate(reason: String) -> WatchdogVerdict {
        let (next, overflow) = consecutiveInstabilities.addingReportingOverflow(1)
        consecutiveInstabilities = overflow ? Int.max : next
        if consecutiveInstabilities >= thresholds.maxConsecutiveFailures {
            return WatchdogVerdict(action: .abortFatal, reason: "\(reason) (exceeded retry limit)")
        }
        return WatchdogVerdict(action: .reduceLRAndRollback, reason: reason)
    }
}

public struct ChampionGuard: Sendable, Codable, Equatable {
    public private(set) var championLoss: Double?
    public private(set) var championStep: Int?
    public private(set) var championPath: String?
    public let minImprovement: Double

    public init(minImprovement: Double = 0.0) throws(ColabTrainerError) {
        guard minImprovement.isFinite, minImprovement >= 0.0 else {
            throw .invalidConfiguration("minImprovement must be finite >= 0")
        }
        self.minImprovement = minImprovement
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(minImprovement: try c.decodeIfPresent(Double.self, forKey: .minImprovement) ?? 0.0)
        if let loss = try c.decodeIfPresent(Double.self, forKey: .championLoss), loss.isFinite, loss >= 0.0 {
            self.championLoss = loss
            self.championStep = try c.decodeIfPresent(Int.self, forKey: .championStep)
            self.championPath = try c.decodeIfPresent(String.self, forKey: .championPath)
        }
    }

    public mutating func shouldPromote(loss: Double, step: Int, path: String) -> Bool {
        guard loss.isFinite, loss >= 0.0, step >= 0, !path.isEmpty else { return false }
        guard let current = championLoss else {
            championLoss = loss
            championStep = step
            championPath = path
            return true
        }
        if loss + minImprovement <= current {
            championLoss = loss
            championStep = step
            championPath = path
            return true
        }
        return false
    }
}
