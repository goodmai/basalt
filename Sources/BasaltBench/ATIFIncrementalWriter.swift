import BasaltCore
import Foundation

public struct ATIFTrajectorySnapshot: Sendable, Codable, Equatable {
    public var schemaVersion: String
    public var taskID: String
    public var model: String
    public var steps: [BenchmarkTrajectoryStep]
    public var passed: Bool
    public var latencyMs: Double
    public var completed: Bool

    public init(
        taskID: String,
        model: String,
        steps: [BenchmarkTrajectoryStep] = []
    ) {
        self.schemaVersion = "ATIF-v1.4"
        self.taskID = taskID
        self.model = model
        self.steps = steps
        self.passed = false
        self.latencyMs = 0
        self.completed = false
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case taskID = "task_id"
        case model, steps, passed
        case latencyMs = "latency_ms"
        case completed
    }
}

public actor ATIFIncrementalWriter {
    public nonisolated let fileURL: URL
    private var snapshot: ATIFTrajectorySnapshot

    public init(directory: URL, taskID: String, model: String) {
        let safeID = Self.sanitizeTaskID(taskID)
        self.fileURL = directory.appending(component: "\(safeID).atif.json")
        self.snapshot = ATIFTrajectorySnapshot(taskID: taskID, model: model)
    }

    public func currentSnapshot() -> ATIFTrajectorySnapshot {
        snapshot
    }

    public func appendStep(_ step: BenchmarkTrajectoryStep) throws(BasaltError) {
        snapshot.steps.append(step)
        try flushAtomic()
    }

    public func appendSteps(_ steps: [BenchmarkTrajectoryStep]) throws(BasaltError) {
        guard !steps.isEmpty else { return }
        snapshot.steps.append(contentsOf: steps)
        try flushAtomic()
    }

    public func finish(passed: Bool, latencyMs: Double) throws(BasaltError) {
        snapshot.passed = passed
        snapshot.latencyMs = latencyMs
        snapshot.completed = true
        try flushAtomic()
    }

    private func flushAtomic() throws(BasaltError) {
        let current = snapshot
        let targetURL = fileURL
        let data: Data
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.nonConformingFloatEncodingStrategy = .convertToString(
                positiveInfinity: "inf",
                negativeInfinity: "-inf",
                nan: "nan"
            )
            data = try encoder.encode(current)
        } catch {
            throw .invalidRequestStructure(details: "atif: cannot encode trajectory: \(error.localizedDescription)")
        }
        try PosixIO.writeAtomic(data: data, to: targetURL)
    }

    public static func sanitizeTaskID(_ raw: String) -> String {
        let cleaned = raw.map { ch -> Character in
            (ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_")) ? ch : "_"
        }
        let result = String(cleaned).trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        let bounded = result.count > 128 ? String(result.prefix(128)) : result
        return bounded.isEmpty ? "task" : bounded
    }
}
