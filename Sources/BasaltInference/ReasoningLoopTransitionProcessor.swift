import Foundation
import MLX
import MLXLMCommon
import BasaltCore

public struct ReasoningLoopDetector: Sendable, Equatable {
    public static let defaultMinReasoningTokens = 64
    public static let defaultWindowSize = 128
    public static let defaultNGramSize = 4

    public let threshold: Double
    public let minReasoningTokens: Int
    public let windowSize: Int
    public let ngramSize: Int
    public private(set) var reasoningTokenCount = 0
    private var window: [Int] = []

    public init(
        threshold: Double,
        minReasoningTokens: Int = defaultMinReasoningTokens,
        windowSize: Int = defaultWindowSize,
        ngramSize: Int = defaultNGramSize
    ) {
        self.threshold = threshold
        self.ngramSize = max(1, ngramSize)
        self.minReasoningTokens = max(1, minReasoningTokens)
        self.windowSize = max(self.ngramSize + 1, windowSize)
    }

    public var currentLoopRate: Double {
        ReasoningTelemetryMath.nGramRepetitionRate(tokens: window, n: ngramSize)
    }

    public var shouldTransition: Bool {
        guard reasoningTokenCount >= minReasoningTokens,
              ReasoningTelemetryMath.isValidReasoningLoopThreshold(threshold)
        else { return false }
        return currentLoopRate >= threshold
    }

    public mutating func record(_ tokenId: Int) {
        reasoningTokenCount += 1
        window.append(tokenId)
        if window.count > windowSize {
            window.removeFirst(window.count - windowSize)
        }
    }

    public mutating func reset() {
        reasoningTokenCount = 0
        window.removeAll(keepingCapacity: true)
    }
}

public struct ReasoningLoopTransitionProcessor: LogitProcessor {
    public struct Spec: Sendable, Equatable {
        public let detector: ReasoningLoopDetector
        public let transitionTokenIds: [Int]
        public let startTokenIds: [Int]
        public let endTokenSequences: [[Int]]
        public let startsInReasoning: Bool
    }

    public enum Phase: Equatable, Sendable {
        case awaitingStart
        case observingReasoning
        case forcing(index: Int)
        case finished
    }

    public let startTokenIds: [Int]
    public let endTokenSequences: [[Int]]
    public let transitionTokenIds: [Int]
    public let startsInReasoning: Bool
    public private(set) var detector: ReasoningLoopDetector
    public private(set) var phase: Phase
    public private(set) var didTriggerTransition = false
    private var pending: [Int] = []
    private var deferredTokens: [MLXArray] = []
    private var recentTokens: [Int] = []

    public init(_ spec: Spec) {
        self.init(
            detector: spec.detector,
            transitionTokenIds: spec.transitionTokenIds,
            startTokenIds: spec.startTokenIds,
            endTokenSequences: spec.endTokenSequences,
            startsInReasoning: spec.startsInReasoning
        )
    }

    public init(
        detector: ReasoningLoopDetector,
        transitionTokenIds: [Int],
        startTokenIds: [Int] = [],
        endTokenSequences: [[Int]],
        startsInReasoning: Bool = true
    ) {
        self.detector = detector
        self.transitionTokenIds = transitionTokenIds
        self.startTokenIds = startTokenIds
        self.endTokenSequences = endTokenSequences.filter { !$0.isEmpty }
        self.startsInReasoning = startsInReasoning
        self.phase = transitionTokenIds.isEmpty ? .finished : (startsInReasoning ? .observingReasoning : .awaitingStart)
    }

    public init(
        detector: ReasoningLoopDetector,
        transitionTokenIds: [Int],
        startTokenId: Int? = nil,
        endTokenId: Int,
        startsInReasoning: Bool = true
    ) {
        self.init(
            detector: detector,
            transitionTokenIds: transitionTokenIds,
            startTokenIds: startTokenId.map { [$0] } ?? [],
            endTokenSequences: [[endTokenId]],
            startsInReasoning: startsInReasoning
        )
    }

    public static func makeSpec(
        detector: ReasoningLoopDetector,
        reasoning: ReasoningConfig,
        transition: ReasoningBudgetTransition,
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> Spec? {
        guard ReasoningTelemetryMath.isValidReasoningLoopThreshold(detector.threshold) else { return nil }
        let startIds = tokenizer.encode(text: reasoning.startDelimiter, addSpecialTokens: false)
        var endSequences: [[Int]] = []
        for delimiter in [reasoning.endDelimiter] + reasoning.implicitEndDelimiters {
            let ids = tokenizer.encode(text: delimiter, addSpecialTokens: false)
            if !ids.isEmpty, !endSequences.contains(ids) { endSequences.append(ids) }
        }
        guard !endSequences.isEmpty else { return nil }
        let forcedText = transition.beforeEndDelimiter + reasoning.endDelimiter + transition.afterEndDelimiter
        let transitionIds = tokenizer.encode(text: forcedText, addSpecialTokens: false)
        guard !transitionIds.isEmpty, transitionIds.allSatisfy({ $0 >= 0 && $0 <= Int(Int32.max) }) else { return nil }
        return Spec(
            detector: detector,
            transitionTokenIds: transitionIds,
            startTokenIds: startIds,
            endTokenSequences: endSequences,
            startsInReasoning: false
        )
    }

    public static func make(
        detector: ReasoningLoopDetector,
        reasoning: ReasoningConfig,
        transition: ReasoningBudgetTransition,
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> ReasoningLoopTransitionProcessor? {
        makeSpec(detector: detector, reasoning: reasoning, transition: transition, tokenizer: tokenizer)
            .map(ReasoningLoopTransitionProcessor.init)
    }

    public func copy() -> ReasoningLoopTransitionProcessor {
        self
    }

    public mutating func prompt(_ prompt: MLXArray) {
        detector.reset()
        pending.removeAll(keepingCapacity: true)
        deferredTokens.removeAll(keepingCapacity: true)
        recentTokens.removeAll(keepingCapacity: true)
        didTriggerTransition = false
        guard !transitionTokenIds.isEmpty else {
            phase = .finished
            return
        }
        var inside = startsInReasoning
        for tokenId in prompt.asArray(Int.self) {
            advanceBoundary(tokenId, inside: &inside)
        }
        pending.removeAll(keepingCapacity: true)
        phase = inside ? .observingReasoning : .awaitingStart
    }

    public func process(logits: MLXArray) -> MLXArray {
        guard case .forcing(let index) = phase, index < transitionTokenIds.count else { return logits }
        return Self.constrain(logits, to: transitionTokenIds[index])
    }

    public mutating func didSample(token: MLXArray) {
        guard phase != .finished else { return }
        deferredTokens.append(token)
        drainDeferred(keep: needsImmediateTracking ? 0 : 1)
    }
}

extension ReasoningLoopTransitionProcessor {
    private var needsImmediateTracking: Bool {
        if case .forcing = phase { return true }
        return false
    }

    private mutating func drainDeferred(keep: Int) {
        var triggerPending = false
        while deferredTokens.count > keep {
            let batch = deferredTokens.removeFirst()
            for tokenId in batch.asArray(Int.self) {
                consume(tokenId, triggerPending: &triggerPending)
                if phase == .finished {
                    deferredTokens.removeAll(keepingCapacity: true)
                    return
                }
            }
            if triggerPending { break }
        }
        if triggerPending {
            engageTransition()
        }
    }

    private mutating func consume(_ tokenId: Int, triggerPending: inout Bool) {
        switch phase {
        case .finished:
            return
        case .forcing(let index):
            guard index < transitionTokenIds.count, tokenId == transitionTokenIds[index] else {
                phase = .finished
                return
            }
            let nextIndex = index + 1
            phase = nextIndex < transitionTokenIds.count ? .forcing(index: nextIndex) : .finished
        case .awaitingStart:
            var inside = false
            advanceBoundary(tokenId, inside: &inside)
            if inside { phase = .observingReasoning }
        case .observingReasoning:
            observeReasoning(tokenId)
            if phase == .observingReasoning, pending.isEmpty, detector.shouldTransition {
                triggerPending = true
            }
        }
    }

    private mutating func observeReasoning(_ tokenId: Int) {
        pending.append(tokenId)
        if endTokenSequences.contains(pending) {
            pending.removeAll(keepingCapacity: true)
            phase = .finished
            return
        }
        let held = Self.longestSuffixProperPrefix(of: pending, matching: endTokenSequences)
        let committedCount = pending.count - held.count
        for index in 0 ..< committedCount {
            let committed = pending[index]
            detector.record(committed)
            recordRecent(committed)
        }
        pending = held
    }

    private mutating func engageTransition() {
        while !deferredTokens.isEmpty {
            let batch = deferredTokens.removeFirst()
            for tokenId in batch.asArray(Int.self) {
                observeReasoning(tokenId)
                if phase == .finished {
                    deferredTokens.removeAll(keepingCapacity: true)
                    return
                }
            }
        }
        guard phase == .observingReasoning, pending.isEmpty, detector.shouldTransition else { return }
        let matched = matchedTransitionPrefixLength()
        if matched >= transitionTokenIds.count {
            phase = .finished
        } else {
            phase = .forcing(index: matched)
            didTriggerTransition = true
        }
    }

    private mutating func recordRecent(_ tokenId: Int) {
        guard !transitionTokenIds.isEmpty else { return }
        recentTokens.append(tokenId)
        if recentTokens.count > transitionTokenIds.count {
            recentTokens.removeFirst(recentTokens.count - transitionTokenIds.count)
        }
    }

    private func matchedTransitionPrefixLength() -> Int {
        let upper = min(recentTokens.count, transitionTokenIds.count)
        guard upper > 0 else { return 0 }
        for length in stride(from: upper, through: 1, by: -1) {
            if recentTokens.suffix(length).elementsEqual(transitionTokenIds.prefix(length)) {
                return length
            }
        }
        return 0
    }

    private mutating func advanceBoundary(_ tokenId: Int, inside: inout Bool) {
        pending.append(tokenId)
        if inside {
            if endTokenSequences.contains(pending) {
                pending.removeAll(keepingCapacity: true)
                inside = false
            } else {
                pending = Self.longestSuffixProperPrefix(of: pending, matching: endTokenSequences)
            }
        } else if !startTokenIds.isEmpty {
            if pending == startTokenIds {
                pending.removeAll(keepingCapacity: true)
                inside = true
            } else {
                pending = Self.longestSuffixProperPrefix(of: pending, matching: [startTokenIds])
            }
        } else {
            pending.removeAll(keepingCapacity: true)
        }
    }

    private static func longestSuffixProperPrefix(of buffer: [Int], matching sequences: [[Int]]) -> [Int] {
        let maxLength = sequences.map(\.count).max() ?? 0
        let upperBound = min(buffer.count, max(0, maxLength - 1))
        guard upperBound > 0 else { return [] }
        for length in stride(from: upperBound, through: 1, by: -1) {
            let suffix = Array(buffer.suffix(length))
            if sequences.contains(where: { $0.count > length && $0.starts(with: suffix) }) {
                return suffix
            }
        }
        return []
    }

    private static func constrain(_ logits: MLXArray, to tokenId: Int) -> MLXArray {
        guard logits.ndim >= 1 else { return logits }
        let vocabularySize = logits.dim(-1)
        guard tokenId >= 0, tokenId < vocabularySize else { return logits }
        let indexShape = Array(logits.shape.dropLast()) + [1]
        let indices = MLXArray.full(indexShape, values: MLXArray(Int32(tokenId)), dtype: .int32)
        let masked = MLXArray.full(
            logits.shape, values: MLXArray.maskFill(for: logits.dtype), dtype: logits.dtype)
        let allowed = MLXArray.zeros(indexShape, dtype: logits.dtype)
        return putAlong(masked, indices, values: allowed, axis: -1)
    }
}
