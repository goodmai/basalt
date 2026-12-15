public struct VerifiedSourceSpanCursor: Sendable, Equatable {
    public static let defaultSuffix = 12
    public static let defaultContinuation = 7
    public static let defaultWideContinuation = 15
    public static let defaultWideSlotCount = 16

    fileprivate enum SuffixEntry: Sendable, Equatable {
        case unique(Int)
        case ambiguous
    }

    public private(set) var history: [Int]
    public let suffix: Int
    public let continuation: Int
    public let wideContinuation: Int
    public let rejectBackoff: Bool

    public private(set) var cursor: Int?
    public private(set) var proposedFrom: Int?
    public private(set) var proposedLength = 0
    public private(set) var usedCursor = false
    private var usedOrdinaryWide = false

    private var starts: [[Int]: SuffixEntry] = [:]
    private var nextStart = 0
    private var wideStarts: [[Int]: SuffixEntry] = [:]
    private var wideNextStart = 0

    public private(set) var hitRounds: [Int] = []
    public private(set) var firstRejections = 0
    public private(set) var wideRounds: [Int] = []
    public private(set) var cursorRoundIndices: [Int] = []
    public private(set) var cursorWideRoundIndices: [Int] = []
    public private(set) var cursorRounds = 0
    public private(set) var cursorKept = 0
    public private(set) var cursorFullAccepts = 0
    public private(set) var cursorFirstRejections = 0
    public private(set) var cursorWideRounds = 0

    public init(
        history: [Int] = [],
        suffix: Int = Self.defaultSuffix,
        continuation: Int = Self.defaultContinuation,
        wideContinuation: Int = Self.defaultWideContinuation,
        rejectBackoff: Bool = true
    ) {
        self.history = []
        self.suffix = suffix
        self.continuation = continuation
        self.wideContinuation = wideContinuation
        self.rejectBackoff = rejectBackoff
        self.extend(history)
    }

    public mutating func extend(_ verified: [Int]) {
        guard !verified.isEmpty else { return }
        history.append(contentsOf: verified)
        guard suffix > 0, continuation > 0 else { return }
        nextStart = Self.indexEntries(
            in: history,
            suffix: suffix,
            continuation: continuation,
            from: nextStart,
            into: &starts
        )
        if wideContinuation > continuation {
            wideNextStart = Self.indexEntries(
                in: history,
                suffix: suffix,
                continuation: wideContinuation,
                from: wideNextStart,
                into: &wideStarts
            )
        }
    }

    public mutating func proposals(wide: Bool = false) -> [Int]? {
        proposedFrom = nil
        proposedLength = 0
        usedCursor = false
        usedOrdinaryWide = false
        let prefix: [Int]
        if let start = lookupStart(in: starts, requiredLength: continuation) {
            prefix = choose(start: start, length: continuation, cursor: false, ordinaryWide: false)
        } else if let start = cursorStart(length: continuation) {
            prefix = choose(start: start, length: continuation, cursor: true, ordinaryWide: false)
        } else {
            return nil
        }
        guard wide else { return prefix }
        return wideProposals(prefix: prefix)?.tokens ?? prefix
    }

    public mutating func wideProposals(prefix: [Int]) -> (tokens: [Int], isOrdinary: Bool)? {
        guard suffix > 0,
              wideContinuation > continuation,
              prefix.count <= wideContinuation
        else {
            return nil
        }
        if let start = lookupStart(in: wideStarts, requiredLength: wideContinuation),
           history[start ..< start + prefix.count].elementsEqual(prefix) {
            let tokens = choose(start: start, length: wideContinuation, cursor: false, ordinaryWide: true)
            return (tokens, true)
        }
        if let start = cursorStart(length: wideContinuation),
           history[start ..< start + prefix.count].elementsEqual(prefix) {
            let tokens = choose(start: start, length: wideContinuation, cursor: true, ordinaryWide: false)
            return (tokens, false)
        }
        return nil
    }

    public mutating func observe(
        emitted: [Int],
        roundIndex: Int,
        firstRejected: Bool?,
        finished: Bool
    ) {
        recordTelemetry(emittedCount: emitted.count, roundIndex: roundIndex, firstRejected: firstRejected)
        cursor = verifiedNextCursor(emitted: emitted, finished: finished)
        let ordinaryWide = usedOrdinaryWide
        proposedFrom = nil
        proposedLength = 0
        usedCursor = false
        usedOrdinaryWide = false
        applyRejectionBackoff(
            roundIndex: roundIndex,
            firstRejected: firstRejected,
            ordinaryWide: ordinaryWide
        )
        if !finished {
            extend(emitted)
        }
    }
}

private extension VerifiedSourceSpanCursor {
    static func indexEntries(
        in history: [Int],
        suffix: Int,
        continuation: Int,
        from nextStart: Int,
        into starts: inout [[Int]: SuffixEntry]
    ) -> Int {
        let stop = history.count - suffix - continuation + 1
        guard stop > nextStart else { return Swift.max(nextStart, 0) }
        for start in nextStart ..< stop {
            let after = start + suffix
            let key = Array(history[start ..< after])
            if let existing = starts[key] {
                if case .unique(let previous) = existing, previous != after {
                    let prevSlice = history[previous ..< previous + continuation]
                    let currSlice = history[after ..< after + continuation]
                    if !prevSlice.elementsEqual(currSlice) {
                        starts[key] = .ambiguous
                    }
                }
            } else {
                starts[key] = .unique(after)
            }
        }
        return Swift.max(nextStart, stop)
    }

    func lookupStart(in table: [[Int]: SuffixEntry], requiredLength: Int) -> Int? {
        guard suffix > 0, requiredLength > 0, history.count >= suffix else {
            return nil
        }
        let key = Array(history[(history.count - suffix) ..< history.count])
        guard case .unique(let start) = table[key],
              start + requiredLength <= history.count
        else {
            return nil
        }
        return start
    }

    func cursorStart(length: Int) -> Int? {
        guard let start = cursor,
              suffix > 0,
              length > 0,
              start >= suffix,
              history.count >= suffix,
              start + length <= history.count
        else {
            return nil
        }
        let sourceSuffix = history[(start - suffix) ..< start]
        let tailSuffix = history[(history.count - suffix) ..< history.count]
        return sourceSuffix.elementsEqual(tailSuffix) ? start : nil
    }

    mutating func choose(start: Int, length: Int, cursor: Bool, ordinaryWide: Bool) -> [Int] {
        proposedFrom = start
        proposedLength = length
        usedCursor = cursor
        usedOrdinaryWide = ordinaryWide
        return Array(history[start ..< start + length])
    }

    func verifiedNextCursor(emitted: [Int], finished: Bool) -> Int? {
        guard !finished,
              let start = proposedFrom,
              proposedLength > 0,
              emitted.count == proposedLength + 1
        else {
            return nil
        }
        let end = start + emitted.count
        guard start >= 0,
              end <= history.count,
              history[start ..< end].elementsEqual(emitted)
        else {
            return nil
        }
        return end
    }

    mutating func recordTelemetry(
        emittedCount: Int,
        roundIndex: Int,
        firstRejected: Bool?
    ) {
        if proposedFrom != nil, proposedLength > continuation {
            wideRounds.append(roundIndex)
        }
        guard usedCursor else { return }
        cursorRounds += 1
        cursorRoundIndices.append(roundIndex)
        cursorKept += emittedCount
        if proposedLength > continuation {
            cursorWideRounds += 1
            cursorWideRoundIndices.append(roundIndex)
        }
        if emittedCount == proposedLength + 1 {
            cursorFullAccepts += 1
        }
        if firstRejected == true {
            cursorFirstRejections += 1
        }
    }

    mutating func applyRejectionBackoff(
        roundIndex: Int,
        firstRejected: Bool?,
        ordinaryWide: Bool
    ) {
        guard let firstRejected else { return }
        hitRounds.append(roundIndex)
        guard firstRejected else { return }
        firstRejections += 1
        guard rejectBackoff, suffix > 0, history.count >= suffix else { return }
        let key = Array(history[(history.count - suffix) ..< history.count])
        starts[key] = .ambiguous
        if ordinaryWide {
            wideStarts[key] = .ambiguous
        }
    }
}
