import Foundation

public struct PHOTONRepeatGuardConfig: Sendable, Codable, Equatable, Hashable {
    public static let defaultNgramSize = 3
    public static let defaultMaxRepeatCount = 2
    public static let defaultConsecutivePriorRepeats = 2
    public static let maxSupportedNgramSize = 16

    public static let defaultProtectedTokenIDs: Set<Int> = [
        0, 1, 2, 3, 4,
        46, 47, 48, 49, 50, 51, 52,
        98, 100, 101, 105, 106,
        255_999, 256_000, 258_880, 258_881, 258_882, 258_883, 258_884
    ]

    public static let defaultBaseStopTokenIDs: Set<Int> = [1, 106]
    public static let defaultToolStopTokenIDs = defaultBaseStopTokenIDs.union([49, 50])
    public static let defaultStopTokenIDs = defaultBaseStopTokenIDs
    public static let disabled = PHOTONRepeatGuardConfig(enabled: false)

    public var enabled: Bool
    public var requiresPromptOnlySCB: Bool
    public var ngramSize: Int
    public var windowSize: Int?
    public var maxRepeatCount: Int
    public var consecutivePriorRepeats: Int
    public var protectedTokenIDs: Set<Int>
    private var stopTokenOverride: Set<Int>?
    public var stopTokenIDs: Set<Int> {
        get { stopTokenOverride ?? Self.defaultBaseStopTokenIDs }
        set { stopTokenOverride = newValue }
    }
    public var marginThreshold: Float?

    enum CodingKeys: String, CodingKey {
        case enabled
        case requiresPromptOnlySCB = "requires_prompt_only_scb"
        case ngramSize = "ngram_size"
        case windowSize = "window_size"
        case maxRepeatCount = "max_repeat_count"
        case consecutivePriorRepeats = "consecutive_prior_repeats"
        case protectedTokenIDs = "protected_token_ids"
        case stopTokenIDs = "stop_token_ids"
        case marginThreshold = "margin_threshold"
    }

    public init(
        enabled: Bool = false,
        requiresPromptOnlySCB: Bool = true,
        ngramSize: Int = Self.defaultNgramSize,
        windowSize: Int? = nil,
        maxRepeatCount: Int = Self.defaultMaxRepeatCount,
        consecutivePriorRepeats: Int = Self.defaultConsecutivePriorRepeats
    ) {
        self.enabled = enabled
        self.requiresPromptOnlySCB = requiresPromptOnlySCB
        self.ngramSize = ngramSize
        self.windowSize = windowSize
        self.maxRepeatCount = maxRepeatCount
        self.consecutivePriorRepeats = consecutivePriorRepeats
        self.protectedTokenIDs = Self.defaultProtectedTokenIDs
        self.marginThreshold = nil
    }

    public init(
        enabled: Bool = false,
        requiresPromptOnlySCB: Bool = true,
        protectedTokenIDs: Set<Int>,
        stopTokenIDs: Set<Int>?,
        windowSize: Int? = nil,
        marginThreshold: Float? = nil
    ) {
        self.enabled = enabled
        self.requiresPromptOnlySCB = requiresPromptOnlySCB
        self.ngramSize = Self.defaultNgramSize
        self.windowSize = windowSize
        self.maxRepeatCount = Self.defaultMaxRepeatCount
        self.consecutivePriorRepeats = Self.defaultConsecutivePriorRepeats
        self.protectedTokenIDs = protectedTokenIDs
        self.stopTokenOverride = stopTokenIDs
        self.marginThreshold = marginThreshold
    }

    public static func p193C(
        stopTokenIDs: Set<Int>? = nil,
        protectedTokenIDs: Set<Int> = defaultProtectedTokenIDs,
        windowSize: Int? = nil,
        requiresPromptOnlySCB: Bool = true,
        marginThreshold: Float? = nil
    ) -> PHOTONRepeatGuardConfig {
        PHOTONRepeatGuardConfig(
            enabled: true,
            requiresPromptOnlySCB: requiresPromptOnlySCB,
            protectedTokenIDs: protectedTokenIDs,
            stopTokenIDs: stopTokenIDs,
            windowSize: windowSize,
            marginThreshold: marginThreshold
        )
    }
}

extension PHOTONRepeatGuardConfig {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        requiresPromptOnlySCB = try c.decodeIfPresent(Bool.self, forKey: .requiresPromptOnlySCB) ?? true
        ngramSize = try c.decodeIfPresent(Int.self, forKey: .ngramSize) ?? Self.defaultNgramSize
        windowSize = try c.decodeIfPresent(Int.self, forKey: .windowSize)
        maxRepeatCount = try c.decodeIfPresent(Int.self, forKey: .maxRepeatCount) ?? Self.defaultMaxRepeatCount
        consecutivePriorRepeats = try c.decodeIfPresent(Int.self, forKey: .consecutivePriorRepeats)
            ?? Self.defaultConsecutivePriorRepeats
        let decodedProtected = try c.decodeIfPresent([Int].self, forKey: .protectedTokenIDs)
        protectedTokenIDs = decodedProtected.map { Set($0) } ?? Self.defaultProtectedTokenIDs
        let decodedStops = try c.decodeIfPresent([Int].self, forKey: .stopTokenIDs)
        stopTokenOverride = decodedStops.map { Set($0) }
        marginThreshold = try c.decodeIfPresent(Float.self, forKey: .marginThreshold)
        _ = try validated()
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(enabled, forKey: .enabled)
        try c.encode(requiresPromptOnlySCB, forKey: .requiresPromptOnlySCB)
        try c.encode(ngramSize, forKey: .ngramSize)
        try c.encodeIfPresent(windowSize, forKey: .windowSize)
        try c.encode(maxRepeatCount, forKey: .maxRepeatCount)
        try c.encode(consecutivePriorRepeats, forKey: .consecutivePriorRepeats)
        try c.encode(protectedTokenIDs.sorted(), forKey: .protectedTokenIDs)
        try c.encodeIfPresent(stopTokenOverride?.sorted(), forKey: .stopTokenIDs)
        if let marginThreshold {
            guard marginThreshold.isFinite, marginThreshold >= 0 else {
                var path = encoder.codingPath
                path.append(CodingKeys.marginThreshold)
                throw EncodingError.invalidValue(
                    marginThreshold,
                    EncodingError.Context(
                        codingPath: path,
                        debugDescription: "repeat_guard margin_threshold must be finite and >= 0, got \(marginThreshold)"
                    )
                )
            }
            try c.encode(marginThreshold, forKey: .marginThreshold)
        }
    }

    public func forTurn(withTools: Bool) -> Self {
        guard withTools, stopTokenOverride == nil else { return self }
        var config = self
        config.stopTokenIDs = Self.defaultToolStopTokenIDs
        return config
    }

    public func isActive(scbVisibilityMode: PHOTONSCBKeyVisibilityMode? = nil) -> Bool {
        guard enabled else { return false }
        if !requiresPromptOnlySCB { return true }
        return scbVisibilityMode == .promptOnlyClamped
    }

    public func validated(path: String = "repeat_guard") throws(BasaltError) -> PHOTONRepeatGuardConfig {
        guard (1 ... Self.maxSupportedNgramSize).contains(ngramSize) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "repeat_guard ngram_size (\(ngramSize)) must be in 1...\(Self.maxSupportedNgramSize)"
            )
        }
        guard maxRepeatCount >= 1 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "repeat_guard max_repeat_count (\(maxRepeatCount)) must be >= 1"
            )
        }
        guard consecutivePriorRepeats >= 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "repeat_guard consecutive_prior_repeats (\(consecutivePriorRepeats)) must be >= 0"
            )
        }
        if let windowSize, windowSize < ngramSize {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "repeat_guard window_size (\(windowSize)) must be >= ngram_size (\(ngramSize))"
            )
        }
        if let marginThreshold, !marginThreshold.isFinite || marginThreshold < 0 {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "repeat_guard margin_threshold (\(marginThreshold)) must be finite and >= 0"
            )
        }
        guard protectedTokenIDs.allSatisfy({ $0 >= 0 }), stopTokenIDs.allSatisfy({ $0 >= 0 }) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "repeat_guard token IDs must be non-negative"
            )
        }
        return self
    }
}

public struct PHOTONRepeatGuardTelemetry: Sendable, Codable, Equatable, Hashable {
    public var steps: Int
    public var triggers: Int
    public var switches: Int
    public var skippedTopSpecial: Int
    public var skippedRunnerSpecial: Int
    public var runnerStops: Int

    enum CodingKeys: String, CodingKey {
        case steps
        case triggers
        case switches
        case skippedTopSpecial = "skipped_top_special"
        case skippedRunnerSpecial = "skipped_runner_special"
        case runnerStops = "runner_stops"
    }

    public init(
        steps: Int = 0,
        triggers: Int = 0,
        switches: Int = 0,
        skippedTopSpecial: Int = 0,
        skippedRunnerSpecial: Int = 0,
        runnerStops: Int = 0
    ) {
        self.steps = steps
        self.triggers = triggers
        self.switches = switches
        self.skippedTopSpecial = skippedTopSpecial
        self.skippedRunnerSpecial = skippedRunnerSpecial
        self.runnerStops = runnerStops
    }

    mutating func incrementSteps() { Self.saturatingIncrement(&steps) }
    mutating func incrementTriggers() { Self.saturatingIncrement(&triggers) }
    mutating func incrementSwitches() { Self.saturatingIncrement(&switches) }
    mutating func incrementSkippedTopSpecial() { Self.saturatingIncrement(&skippedTopSpecial) }
    mutating func incrementSkippedRunnerSpecial() { Self.saturatingIncrement(&skippedRunnerSpecial) }
    mutating func incrementRunnerStops() { Self.saturatingIncrement(&runnerStops) }

    private static func saturatingIncrement(_ value: inout Int) {
        if value < Int.max { value += 1 }
    }
}

public enum PHOTONRepeatGuardDecision: Sendable, Equatable, Hashable {
    case keep(tokenID: Int)
    case switchToRunnerUp(from: Int, to: Int)
    case skipTopSpecial(tokenID: Int)
    case skipRunnerSpecial(top: Int, runnerUp: Int)

    public var selectedTokenID: Int {
        switch self {
        case .keep(let tokenID): tokenID
        case .switchToRunnerUp(_, let to): to
        case .skipTopSpecial(let tokenID): tokenID
        case .skipRunnerSpecial(let top, _): top
        }
    }

    public var didSwitch: Bool {
        if case .switchToRunnerUp = self { return true }
        return false
    }
}

public struct PHOTONRepeatGuardState: Sendable, Equatable {
    private enum NGramKey: Hashable, Sendable {
        case trigram(Int, Int, Int)
        case general([Int])
    }

    public let config: PHOTONRepeatGuardConfig
    public var scbVisibilityMode: PHOTONSCBKeyVisibilityMode?
    public private(set) var telemetry: PHOTONRepeatGuardTelemetry

    private var tokenBuffer: [Int]
    private var ringHead: Int
    private var ngramCounts: [NGramKey: Int]
    private var consecutiveRepeatRun: Int

    public init(
        config: PHOTONRepeatGuardConfig = .disabled,
        scbVisibilityMode: PHOTONSCBKeyVisibilityMode? = nil
    ) {
        self.config = config
        self.scbVisibilityMode = scbVisibilityMode
        self.telemetry = PHOTONRepeatGuardTelemetry()
        self.tokenBuffer = []
        self.ringHead = 0
        self.ngramCounts = [:]
        self.consecutiveRepeatRun = 0
    }

    public var isActive: Bool {
        config.isActive(scbVisibilityMode: scbVisibilityMode)
    }

    public var committedTokenCount: Int {
        tokenBuffer.count
    }

    public var committedTokens: [Int] {
        guard ringHead != 0, !tokenBuffer.isEmpty else { return tokenBuffer }
        return Array(tokenBuffer[ringHead...]) + Array(tokenBuffer[..<ringHead])
    }

    public func isProtectedOrStop(_ tokenID: Int) -> Bool {
        config.protectedTokenIDs.contains(tokenID) || config.stopTokenIDs.contains(tokenID)
    }

    public func wouldTrigger(candidateTokenID: Int) -> Bool {
        guard isActive else { return false }
        let requiredPrior = Swift.max(0, config.consecutivePriorRepeats)
        guard consecutiveRepeatRun >= requiredPrior else { return false }
        guard let gram = tailNGramKey(appending: candidateTokenID) else { return false }
        return (ngramCounts[gram] ?? 0) >= Swift.max(1, config.maxRepeatCount)
    }

    public mutating func evaluate(
        top1ID: Int,
        top1Logit: Float,
        top2ID: Int,
        top2Logit: Float
    ) -> PHOTONRepeatGuardDecision {
        guard isActive else { return .keep(tokenID: top1ID) }
        telemetry.incrementSteps()
        guard top1Logit.isFinite, wouldTrigger(candidateTokenID: top1ID) else {
            return .keep(tokenID: top1ID)
        }
        if isProtectedOrStop(top1ID) {
            telemetry.incrementTriggers()
            telemetry.incrementSkippedTopSpecial()
            return .skipTopSpecial(tokenID: top1ID)
        }
        guard top2Logit.isFinite, top2ID != top1ID, top2ID >= 0 else {
            return .keep(tokenID: top1ID)
        }
        if let threshold = config.marginThreshold {
            guard threshold.isFinite, threshold >= 0 else { return .keep(tokenID: top1ID) }
            if (Double(top1Logit) - Double(top2Logit)) > Double(threshold) {
                return .keep(tokenID: top1ID)
            }
        }
        return decideRunnerUp(top1ID: top1ID, top2ID: top2ID)
    }

    @discardableResult
    public mutating func step(
        top1ID: Int,
        top1Logit: Float,
        top2ID: Int,
        top2Logit: Float
    ) -> PHOTONRepeatGuardDecision {
        let decision = evaluate(top1ID: top1ID, top1Logit: top1Logit, top2ID: top2ID, top2Logit: top2Logit)
        recordEmitted(decision.selectedTokenID)
        return decision
    }

    public mutating func recordEmitted(_ tokenID: Int) {
        if let gram = tailNGramKey(appending: tokenID) {
            let priorCount = ngramCounts[gram] ?? 0
            if priorCount > 0 {
                if consecutiveRepeatRun < Int.max { consecutiveRepeatRun += 1 }
            } else {
                consecutiveRepeatRun = 0
            }
            ngramCounts[gram] = priorCount + 1
        }
        appendToWindow(tokenID)
    }

    public mutating func reset(preservingTelemetry: Bool = false) {
        tokenBuffer.removeAll(keepingCapacity: true)
        ringHead = 0
        ngramCounts.removeAll(keepingCapacity: true)
        consecutiveRepeatRun = 0
        if !preservingTelemetry {
            telemetry = PHOTONRepeatGuardTelemetry()
        }
    }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.config == rhs.config
            && lhs.scbVisibilityMode == rhs.scbVisibilityMode
            && lhs.telemetry == rhs.telemetry
            && lhs.consecutiveRepeatRun == rhs.consecutiveRepeatRun
            && lhs.ngramCounts == rhs.ngramCounts
            && lhs.committedTokens == rhs.committedTokens
    }
}

extension PHOTONRepeatGuardState {
    private var effectiveNgramSize: Int {
        Swift.max(1, config.ngramSize)
    }

    private var effectiveWindowSize: Int? {
        config.windowSize.map { Swift.max(effectiveNgramSize, $0) }
    }

    private mutating func decideRunnerUp(top1ID: Int, top2ID: Int) -> PHOTONRepeatGuardDecision {
        telemetry.incrementTriggers()
        if config.stopTokenIDs.contains(top2ID) {
            telemetry.incrementSwitches()
            telemetry.incrementRunnerStops()
            return .switchToRunnerUp(from: top1ID, to: top2ID)
        }
        if config.protectedTokenIDs.contains(top2ID) {
            telemetry.incrementSkippedRunnerSpecial()
            return .skipRunnerSpecial(top: top1ID, runnerUp: top2ID)
        }
        telemetry.incrementSwitches()
        return .switchToRunnerUp(from: top1ID, to: top2ID)
    }

    private func token(atLogicalIndex index: Int) -> Int {
        let physical = ringHead == 0 ? index : (ringHead + index) % tokenBuffer.count
        return tokenBuffer[physical]
    }

    private func tailNGramKey(appending nextToken: Int) -> NGramKey? {
        let n = effectiveNgramSize
        guard tokenBuffer.count >= n - 1 else { return nil }
        if n == 3 {
            return .trigram(
                token(atLogicalIndex: tokenBuffer.count - 2),
                token(atLogicalIndex: tokenBuffer.count - 1),
                nextToken
            )
        }
        if n == 1 {
            return .general([nextToken])
        }
        var slice: [Int] = []
        slice.reserveCapacity(n)
        for idx in (tokenBuffer.count - (n - 1)) ..< tokenBuffer.count {
            slice.append(token(atLogicalIndex: idx))
        }
        slice.append(nextToken)
        return .general(slice)
    }

    private func headNGramKey() -> NGramKey? {
        let n = effectiveNgramSize
        guard tokenBuffer.count >= n else { return nil }
        if n == 3 {
            return .trigram(
                token(atLogicalIndex: 0),
                token(atLogicalIndex: 1),
                token(atLogicalIndex: 2)
            )
        }
        var slice: [Int] = []
        slice.reserveCapacity(n)
        for idx in 0 ..< n {
            slice.append(token(atLogicalIndex: idx))
        }
        return .general(slice)
    }

    private mutating func appendToWindow(_ tokenID: Int) {
        guard let limit = effectiveWindowSize else {
            tokenBuffer.append(tokenID)
            return
        }
        if tokenBuffer.count < limit {
            tokenBuffer.append(tokenID)
            return
        }
        if let outgoing = headNGramKey() {
            decrementNGram(outgoing)
        }
        tokenBuffer[ringHead] = tokenID
        ringHead = (ringHead + 1) % limit
    }

    private mutating func decrementNGram(_ key: NGramKey) {
        guard let count = ngramCounts[key] else { return }
        if count <= 1 {
            ngramCounts.removeValue(forKey: key)
        } else {
            ngramCounts[key] = count - 1
        }
    }
}
