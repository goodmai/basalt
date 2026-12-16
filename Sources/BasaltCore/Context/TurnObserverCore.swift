import Foundation

public enum TurnObserverSignal: String, Sendable, Equatable, Hashable, Codable {
    case stuckLoop
    case toolChurn
    case difficultySpike
    case frustration
}

public enum TurnObserverSeverity: Int, Sendable, Equatable, Comparable, Codable {
    case nominal = 0
    case advisory = 1
    case escalate = 2

    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

public struct TurnToolInvocation: Sendable, Equatable, Codable {
    public let name: String
    public let argumentsDigest: String
    public let succeeded: Bool
    public let targetPath: String?

    public init(name: String, argumentsDigest: String, succeeded: Bool, targetPath: String? = nil) {
        self.name = name
        self.argumentsDigest = argumentsDigest
        self.succeeded = succeeded
        self.targetPath = targetPath
    }
}

public struct TurnOutcomeRecord: Sendable, Equatable, Codable {
    public let turnIndex: Int
    public let toolCalls: [TurnToolInvocation]
    public let tokensGenerated: TokenCount
    public let userFeedback: String?

    public init(
        turnIndex: Int,
        toolCalls: [TurnToolInvocation] = [],
        tokensGenerated: TokenCount = TokenCount(0),
        userFeedback: String? = nil
    ) {
        self.turnIndex = turnIndex
        self.toolCalls = toolCalls
        self.tokensGenerated = tokensGenerated
        self.userFeedback = userFeedback
    }

    public var hasFailures: Bool {
        toolCalls.contains { !$0.succeeded }
    }
}

public struct TurnObserverConfig: Sendable, Equatable {
    public let windowSize: Int
    public let identicalCallRepeatThreshold: Int
    public let consecutiveFailureThreshold: Int
    public let fileChurnThreshold: Int
    public let difficultySpikeMultiplier: Double
    public let minDifficultySpikeTokens: TokenCount

    public init(
        windowSize: Int = 8,
        identicalCallRepeatThreshold: Int = 2,
        consecutiveFailureThreshold: Int = 3,
        fileChurnThreshold: Int = 3,
        difficultySpikeMultiplier: Double = 2.5,
        minDifficultySpikeTokens: TokenCount = TokenCount(2048)
    ) {
        self.windowSize = max(2, windowSize)
        self.identicalCallRepeatThreshold = max(2, identicalCallRepeatThreshold)
        self.consecutiveFailureThreshold = max(2, consecutiveFailureThreshold)
        self.fileChurnThreshold = max(2, fileChurnThreshold)
        self.difficultySpikeMultiplier = max(1.25, difficultySpikeMultiplier)
        self.minDifficultySpikeTokens = TokenCount(max(64, minDifficultySpikeTokens.rawValue))
    }
}

public struct TurnObservationAssessment: Sendable, Equatable, Codable {
    public let signals: Set<TurnObserverSignal>
    public let severity: TurnObserverSeverity
    public let requiresAdvisor: Bool
    public let reason: String
    public let recommendedPrompt: String?

    public init(
        signals: Set<TurnObserverSignal>,
        severity: TurnObserverSeverity,
        requiresAdvisor: Bool,
        reason: String,
        recommendedPrompt: String?
    ) {
        self.signals = signals
        self.severity = severity
        self.requiresAdvisor = requiresAdvisor
        self.reason = reason
        self.recommendedPrompt = recommendedPrompt
    }
}

public enum TurnObserverAnalyzer {
    private static let frustrationMarkers = [
        "still broken", "not working", "wrong", "you already tried", "stop repeating", "stuck"
    ]

    public static func analyze(
        _ history: [TurnOutcomeRecord],
        config: TurnObserverConfig = .init()
    ) -> TurnObservationAssessment {
        let window = Array(history.suffix(config.windowSize))
        guard !window.isEmpty else {
            return TurnObservationAssessment(
                signals: [],
                severity: .nominal,
                requiresAdvisor: false,
                reason: "empty turn window",
                recommendedPrompt: nil
            )
        }
        var signals: Set<TurnObserverSignal> = []
        var reasons: [String] = []
        let calls = window.flatMap(\.toolCalls)

        if let loopReason = detectStuckLoop(calls: calls, threshold: config.identicalCallRepeatThreshold) {
            signals.insert(.stuckLoop)
            reasons.append(loopReason)
        }
        if let churnReason = detectToolChurn(window: window, calls: calls, config: config) {
            signals.insert(.toolChurn)
            reasons.append(churnReason)
        }
        if let spikeReason = detectDifficultySpike(window: window, config: config) {
            signals.insert(.difficultySpike)
            reasons.append(spikeReason)
        }
        if let frustrationReason = detectFrustration(latest: window[window.count - 1]) {
            signals.insert(.frustration)
            reasons.append(frustrationReason)
        }
        return synthesize(signals: signals, reasons: reasons)
    }

    private static func detectStuckLoop(calls: [TurnToolInvocation], threshold: Int) -> String? {
        var counts: [String: Int] = [:]
        for call in calls {
            let key = "\(call.name)|\(call.argumentsDigest)"
            let next = (counts[key] ?? 0) + 1
            counts[key] = next
            if next >= threshold && !call.succeeded {
                return "repeated failing call \(call.name) (\(next)x)"
            }
            if next >= threshold + 1 {
                return "identical call loop on \(call.name) (\(next)x)"
            }
        }
        if calls.count >= 4 {
            let tail = Array(calls.suffix(4))
            let a0 = "\(tail[0].name)|\(tail[0].argumentsDigest)"
            let a1 = "\(tail[1].name)|\(tail[1].argumentsDigest)"
            let a2 = "\(tail[2].name)|\(tail[2].argumentsDigest)"
            let a3 = "\(tail[3].name)|\(tail[3].argumentsDigest)"
            if a0 == a2 && a1 == a3 && a0 != a1 {
                return "alternating cycle \(tail[0].name) <-> \(tail[1].name)"
            }
        }
        return nil
    }

    private static func detectToolChurn(
        window: [TurnOutcomeRecord],
        calls: [TurnToolInvocation],
        config: TurnObserverConfig
    ) -> String? {
        var trailingFailures = 0
        for call in calls.reversed() {
            if call.succeeded { break }
            trailingFailures += 1
        }
        if trailingFailures >= config.consecutiveFailureThreshold {
            return "\(trailingFailures) consecutive failing tool calls"
        }
        var targetFailures: [String: Int] = [:]
        for turn in window {
            let paths = Set(turn.toolCalls.compactMap { $0.succeeded ? nil : $0.targetPath })
            for path in paths {
                let next = (targetFailures[path] ?? 0) + 1
                targetFailures[path] = next
                if next >= config.fileChurnThreshold {
                    return "repeated failed edits on \(path) (\(next) turns)"
                }
            }
        }
        return nil
    }

    private static func detectDifficultySpike(
        window: [TurnOutcomeRecord],
        config: TurnObserverConfig
    ) -> String? {
        guard window.count >= 2 else { return nil }
        let latest = window[window.count - 1]
        let prior = window.dropLast()
        let avgTokens = Double(prior.reduce(0) { $0 + $1.tokensGenerated.rawValue }) / Double(prior.count)
        if latest.tokensGenerated >= config.minDifficultySpikeTokens,
           avgTokens > 0,
           Double(latest.tokensGenerated.rawValue) >= avgTokens * config.difficultySpikeMultiplier {
            return "token surge \(latest.tokensGenerated) vs avg \(Int(avgTokens))"
        }
        let avgCalls = Double(prior.reduce(0) { $0 + $1.toolCalls.count }) / Double(prior.count)
        let failedLatest = latest.toolCalls.filter { !$0.succeeded }.count
        if latest.toolCalls.count >= 4,
           failedLatest >= 2,
           avgCalls > 0,
           Double(latest.toolCalls.count) >= avgCalls * config.difficultySpikeMultiplier {
            return "tool fanout spike (\(latest.toolCalls.count) calls, \(failedLatest) failed)"
        }
        return nil
    }

    private static func detectFrustration(latest: TurnOutcomeRecord) -> String? {
        guard let feedback = latest.userFeedback?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !feedback.isEmpty else {
            return nil
        }
        if let match = frustrationMarkers.first(where: { feedback.contains($0) }) {
            return "user correction signal (\(match))"
        }
        return nil
    }

    private static func synthesize(
        signals: Set<TurnObserverSignal>,
        reasons: [String]
    ) -> TurnObservationAssessment {
        if signals.isEmpty {
            return TurnObservationAssessment(
                signals: [],
                severity: .nominal,
                requiresAdvisor: false,
                reason: "nominal progress",
                recommendedPrompt: nil
            )
        }
        let escalate = signals.contains(.stuckLoop)
            || signals.contains(.toolChurn)
            || signals.contains(.frustration)
            || signals.count >= 2
        let severity: TurnObserverSeverity = escalate ? .escalate : .advisory
        let summary = reasons.joined(separator: "; ")
        let labels = signals.map(\.rawValue).sorted().joined(separator: ", ")
        let prompt = "Observer intervention (\(labels)): \(summary). Pause repetitive retries, inspect the underlying cause, and choose a different strategy."
        return TurnObservationAssessment(
            signals: signals,
            severity: severity,
            requiresAdvisor: true,
            reason: summary,
            recommendedPrompt: prompt
        )
    }
}

public struct TurnObserverState: Sendable, Equatable {
    public private(set) var enabled: Bool
    public private(set) var history: [TurnOutcomeRecord] = []
    public private(set) var isEvaluating: Bool = false
    public private(set) var deferredRescan: Bool = false
    public private(set) var resetEpoch: UInt64 = 0
    public private(set) var isTurnActive: Bool = false
    public private(set) var pendingAdvisor: TurnObservationAssessment?

    public init(enabled: Bool = true) {
        self.enabled = enabled
    }

    public mutating func setEnabled(_ enabled: Bool) {
        self.enabled = enabled
        if !enabled {
            isEvaluating = false
            resetEpoch &+= 1
            pendingAdvisor = nil
            deferredRescan = false
        }
    }

    public mutating func recordOutcome(_ outcome: TurnOutcomeRecord, maxHistory: Int) -> Bool {
        history.append(outcome)
        if history.count > maxHistory {
            history.removeFirst(history.count - maxHistory)
        }
        guard enabled else { return false }
        if isEvaluating {
            deferredRescan = true
            return false
        }
        isEvaluating = true
        return true
    }

    public mutating func consumeDeferredRescan() -> Bool {
        guard enabled, deferredRescan else {
            isEvaluating = false
            return false
        }
        deferredRescan = false
        return true
    }

    public mutating func finishEvaluation(epoch: UInt64, assessment: TurnObservationAssessment?) {
        guard enabled, epoch == resetEpoch else { return }
        if let assessment, assessment.requiresAdvisor {
            pendingAdvisor = assessment
        }
    }

    public mutating func cancelEvaluation(epoch: UInt64) {
        guard epoch == resetEpoch else { return }
        isEvaluating = false
    }

    public mutating func turnStarted() -> TurnObservationAssessment? {
        isTurnActive = true
        let claimed = pendingAdvisor
        pendingAdvisor = nil
        return claimed
    }

    public mutating func turnFinished() {
        isTurnActive = false
    }

    public mutating func reset() {
        resetEpoch &+= 1
        history.removeAll()
        isEvaluating = false
        deferredRescan = false
        isTurnActive = false
        pendingAdvisor = nil
    }
}
