public struct EnvBatch<Environment: TaskEnvironment>: Sendable {
    public private(set) var environments: [Environment]

    public init(_ environments: [Environment]) {
        self.environments = environments
    }

    public var count: Int { environments.count }

    public func writeObservations(into tokens: inout [UInt8]) {
        let length = Environment.spec.observationLength
        if tokens.count != count * length { tokens = [UInt8](repeating: 0, count: count * length) }
        for index in environments.indices {
            environments[index].writeObservation(into: &tokens, at: index * length)
        }
    }

    public func writeMasks(into words: inout [UInt64]) {
        let width = Environment.spec.maskWords
        if words.count != count * width { words = [UInt64](repeating: 0, count: count * width) }
        let copyWords = min(width, ActionMask.wordCount)
        for index in environments.indices {
            let base = index * width
            guard environments[index].outcome == .ongoing else {
                for word in 0 ..< width { words[base + word] = 0 }
                continue
            }
            let mask = environments[index].legalMask
            for word in 0 ..< copyWords { words[base + word] = mask.words[word] }
            for word in copyWords ..< width { words[base + word] = 0 }
        }
    }

    public mutating func step(_ actions: [Int], results: inout [StepResult]) throws(EnvError) {
        guard actions.count == count else { throw .malformed("expected \(count) actions, got \(actions.count)") }
        results.removeAll(keepingCapacity: true)
        for index in environments.indices {
            let outcome = environments[index].outcome
            guard outcome == .ongoing else {
                results.append(StepResult(outcome: outcome, sideToMoveChanged: false))
                continue
            }
            results.append(try environments[index].step(actions[index]))
        }
    }

    public mutating func replace(at index: Int, with environment: Environment) {
        environments[index] = environment
    }
}
