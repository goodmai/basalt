import Foundation

public enum UzuLazyGrammarEngagementState: Sendable, Equatable {
    case always
    case triggered(triggerSequence: [Int], matchHistory: [Int])

    public static func triggered(sequence: [Int]) -> UzuLazyGrammarEngagementState {
        .triggered(triggerSequence: sequence, matchHistory: [])
    }

    public var isEngaged: Bool {
        switch self {
        case .always:
            return true
        case .triggered(let triggerSequence, let matchHistory):
            return triggerSequence.isEmpty || matchHistory.last == triggerSequence.count
        }
    }

    public var matchedPrefixLength: Int {
        switch self {
        case .always:
            return 0
        case .triggered(_, let matchHistory):
            return matchHistory.last ?? 0
        }
    }

    public mutating func acceptToken(_ tokenID: Int) {
        switch self {
        case .always:
            return
        case .triggered(let triggerSequence, var matchHistory):
            guard !triggerSequence.isEmpty else { return }
            let matched = matchHistory.last ?? 0
            let next = Self.advance(triggerSequence: triggerSequence, matched: matched, tokenID: tokenID)
            matchHistory.append(next)
            self = .triggered(triggerSequence: triggerSequence, matchHistory: matchHistory)
        }
    }

    public mutating func acceptTokens(_ tokenIDs: [Int]) {
        for tokenID in tokenIDs {
            acceptToken(tokenID)
        }
    }

    @discardableResult
    public mutating func rollback(_ count: Int) -> Int {
        guard count > 0 else { return 0 }
        switch self {
        case .always:
            return count
        case .triggered(let triggerSequence, var matchHistory):
            let fullMatch = triggerSequence.count
            var grammarTokens = 0
            for _ in 0 ..< count {
                guard matchHistory.popLast() != nil else { break }
                let prior = matchHistory.last ?? 0
                if fullMatch == 0 || prior == fullMatch {
                    grammarTokens += 1
                }
            }
            self = .triggered(triggerSequence: triggerSequence, matchHistory: matchHistory)
            return grammarTokens
        }
    }

    private static func advance(triggerSequence: [Int], matched: Int, tokenID: Int) -> Int {
        if matched == triggerSequence.count {
            return matched
        }
        var length = matched + 1
        while length > 0 {
            if triggerSequence[length - 1] == tokenID {
                let start = matched + 1 - length
                if triggerSequence[start ..< matched] == triggerSequence[0 ..< (length - 1)] {
                    return length
                }
            }
            length -= 1
        }
        return 0
    }
}

public struct UzuLazyGrammarEngagementMetrics: Codable, Sendable, Equatable {
    public var totalSteps: Int = 0
    public var unconstrainedSteps: Int = 0
    public var constrainedSteps: Int = 0
    public var rollbackCount: Int = 0
    public var rolledBackGrammarTokens: Int = 0

    public init() {}

    public var skippedMaskRatio: Double {
        guard totalSteps > 0 else { return 0 }
        return Double(unconstrainedSteps) / Double(totalSteps)
    }
}

public struct UzuLazyGrammarDriver: Sendable, Equatable {
    public private(set) var state: UzuLazyGrammarEngagementState
    public private(set) var metrics = UzuLazyGrammarEngagementMetrics()

    public init(state: UzuLazyGrammarEngagementState) {
        self.state = state
    }

    public init(triggerSequence: [Int]?) {
        if let seq = triggerSequence, !seq.isEmpty {
            self.state = .triggered(sequence: seq)
        } else {
            self.state = .always
        }
    }

    public var shouldApplyBitmask: Bool {
        state.isEngaged
    }

    public mutating func step(evaluatingBitmask computeMask: () -> Bool) -> Bool {
        metrics.totalSteps += 1
        guard state.isEngaged else {
            metrics.unconstrainedSteps += 1
            return false
        }
        metrics.constrainedSteps += 1
        return computeMask()
    }

    public mutating func commitToken(_ tokenID: Int) -> Bool {
        let wasEngaged = state.isEngaged
        state.acceptToken(tokenID)
        return wasEngaged
    }

    @discardableResult
    public mutating func rollback(tokens count: Int) -> Int {
        let grammarRolledBack = state.rollback(count)
        if count > 0 {
            metrics.rollbackCount += 1
            metrics.rolledBackGrammarTokens += grammarRolledBack
        }
        return grammarRolledBack
    }
}
