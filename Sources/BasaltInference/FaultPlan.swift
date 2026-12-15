import Foundation
import Synchronization

struct FaultPlan: Sendable {
    enum Point: CaseIterable, Sendable, Hashable {
        case tokenize, restoreFromDisk, snapshotBoundary, anchorOffsets, launch, settle, keep, load, unload
        case diskPersist, diskRestore, toolExecute
    }

    enum Fault: Error, CaseIterable, Sendable {
        case cancellation, modelError, metalTimeout
    }

    struct Rule: Sendable, Equatable {
        var point: Point
        var fault: Fault
        var afterCount: Int
        var exactCount: Int?
        var delay: Duration?

        init(
            point: Point,
            fault: Fault = .modelError,
            afterCount: Int = 1,
            exactCount: Int? = nil,
            delay: Duration? = nil
        ) {
            self.point = point
            self.fault = fault
            self.afterCount = max(1, afterCount)
            self.exactCount = exactCount
            self.delay = delay
        }

        func matches(hitCount: Int) -> Bool {
            if let exactCount {
                return hitCount == exactCount
            }
            return hitCount >= afterCount
        }
    }

    private final class HitTracker: Sendable {
        let counts = Mutex<[Point: Int]>([:])

        func record(_ point: Point) -> Int {
            counts.withLock { table in
                let next = table[point, default: 0] + 1
                table[point] = next
                return next
            }
        }

        func count(for point: Point) -> Int {
            counts.withLock { $0[point, default: 0] }
        }

        func reset() {
            counts.withLock { $0.removeAll() }
        }
    }

    var point: Point?
    var fault: Fault
    var rules: [Rule]
    private let tracker = HitTracker()

    init(
        point: Point? = nil,
        fault: Fault = .modelError,
        afterCount: Int = 1,
        exactCount: Int? = nil,
        delay: Duration? = nil
    ) {
        self.point = point
        self.fault = fault
        if let point {
            self.rules = [Rule(point: point, fault: fault, afterCount: afterCount, exactCount: exactCount, delay: delay)]
        } else {
            self.rules = []
        }
    }

    init(rules: [Rule]) {
        self.point = rules.first?.point
        self.fault = rules.first?.fault ?? .modelError
        self.rules = rules
    }

    var endsStream: Bool {
        let active = activeRule(for: .settle) != nil || activeRule(for: .keep) != nil
        return point == .settle || point == .keep || active
    }

    func hitCount(for here: Point) -> Int {
        tracker.count(for: here)
    }

    func resetCounts() {
        tracker.reset()
    }

    func check(_ here: Point) throws {
        guard let rule = nextMatchingRule(for: here) else { return }
        throw thrownError(for: rule.fault)
    }

    func checkAsync(
        _ here: Point,
        sleep: (@Sendable (Duration) async throws -> Void)? = nil
    ) async throws {
        guard let rule = nextMatchingRule(for: here) else { return }
        if let delay = rule.delay, delay > .zero, let sleep {
            try await sleep(delay)
        }
        throw thrownError(for: rule.fault)
    }

    private func nextMatchingRule(for here: Point) -> Rule? {
        let hit = tracker.record(here)
        if let explicit = rules.first(where: { $0.point == here && $0.matches(hitCount: hit) }) {
            return explicit
        }
        if rules.isEmpty, point == here {
            return Rule(point: here, fault: fault)
        }
        return nil
    }

    private func activeRule(for here: Point) -> Rule? {
        rules.first { $0.point == here }
    }

    private func thrownError(for kind: Fault) -> any Error {
        kind == .cancellation ? CancellationError() : kind as any Error
    }
}

extension MLXInferenceEngine {
    func inject(_ plan: FaultPlan) {
        faults = plan
    }

    func checkInvariants(idle: Bool = false) -> [String] {
        var problems = readPromptCaches { $0.checkInvariants(leases: idle ? 0 : nil) }
        if !launches.keys.allSatisfy({ leases[$0] != nil }) {
            problems.append("a launch outlived its lease")
        }
        if idle, !leases.isEmpty || !launches.isEmpty {
            problems.append("\(leases.count) leases and \(launches.count) launches held while idle")
        }
        return problems
    }
}
