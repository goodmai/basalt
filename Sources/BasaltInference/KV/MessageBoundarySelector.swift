import Foundation

public struct MessageBoundaryPolicy: Sendable, Equatable {
    public var minPrefix: Int
    public var maxTail: Int

    public init(
        minPrefix: Int = MessageBoundarySelector.defaultMinPrefix,
        maxTail: Int = MessageBoundarySelector.defaultMaxTail
    ) {
        self.minPrefix = minPrefix
        self.maxTail = maxTail
    }
}

public enum MessageBoundarySelector {
    public static let defaultMinPrefix = 8192
    public static let defaultMaxTail = 1024

    public static func boundary(
        tokens: [Int],
        resume: Int,
        turnAt: Int,
        turnToken: Int,
        policy: MessageBoundaryPolicy = MessageBoundaryPolicy()
    ) -> Int? {
        guard resume >= 0,
              turnToken >= 0,
              turnAt > resume,
              turnAt < tokens.count,
              tokens[turnAt] == turnToken,
              policy.minPrefix >= 0,
              policy.maxTail > 0
        else { return nil }
        var i = turnAt - 1
        while i > resume {
            if turnAt - i > policy.maxTail { return nil }
            if tokens[i] == turnToken {
                return i >= policy.minPrefix ? i : nil
            }
            i -= 1
        }
        return nil
    }

    public static func insertIntoCuts(
        _ cuts: [Int],
        tokens: [Int],
        resume: Int,
        boundaryLimit: Int,
        turnToken: Int,
        policy: MessageBoundaryPolicy = MessageBoundaryPolicy()
    ) -> [Int] {
        guard boundaryLimit > resume, boundaryLimit <= tokens.count else { return cuts }
        let searchLimit = min(boundaryLimit, tokens.count - 1)
        var turnAt: Int?
        var idx = searchLimit
        while idx > resume {
            if tokens[idx] == turnToken {
                turnAt = idx
                break
            }
            idx -= 1
        }
        guard let turnAt,
              let cut = boundary(
                tokens: tokens,
                resume: resume,
                turnAt: turnAt,
                turnToken: turnToken,
                policy: policy
              ),
              cut > resume,
              cut < boundaryLimit
        else { return cuts }
        if cuts.contains(cut) { return cuts }
        return (cuts + [cut]).sorted()
    }
}
