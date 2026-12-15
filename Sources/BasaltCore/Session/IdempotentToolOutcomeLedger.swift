import Foundation

public struct ToolOutcomeRecord: Codable, Sendable, Equatable {
    public let toolCallId: String
    public let toolName: String
    public let output: String
    public let isError: Bool
    public let recordedAt: Date
    public let metadata: [String: String]

    public init(
        toolCallId: String,
        toolName: String,
        output: String,
        isError: Bool = false,
        recordedAt: Date = Date(),
        metadata: [String: String] = [:]
    ) {
        self.toolCallId = toolCallId
        self.toolName = toolName
        self.output = output
        self.isError = isError
        self.recordedAt = recordedAt
        self.metadata = metadata
    }
}

public struct ToolExecutionResolution: Sendable, Equatable {
    public let outcome: ToolOutcomeRecord
    public let wasReplayed: Bool

    public init(outcome: ToolOutcomeRecord, wasReplayed: Bool) {
        self.outcome = outcome
        self.wasReplayed = wasReplayed
    }
}

public struct IdempotentToolOutcomeState: Codable, Sendable, Equatable {
    public let maxEntries: Int
    public private(set) var entries: [String: ToolOutcomeRecord]
    public private(set) var insertionOrder: [String]

    public init(
        maxEntries: Int = 1024,
        entries: [String: ToolOutcomeRecord] = [:],
        insertionOrder: [String] = []
    ) {
        self.maxEntries = max(1, maxEntries)
        self.entries = entries
        self.insertionOrder = insertionOrder
    }

    public func lookup(_ toolCallId: String) -> ToolOutcomeRecord? {
        entries[toolCallId]
    }

    public mutating func record(_ outcome: ToolOutcomeRecord) {
        let id = outcome.toolCallId
        guard !id.isEmpty else { return }
        if entries[id] != nil {
            entries[id] = outcome
            return
        }
        entries[id] = outcome
        insertionOrder.append(id)
        while insertionOrder.count > maxEntries {
            let evicted = insertionOrder.removeFirst()
            entries.removeValue(forKey: evicted)
        }
    }
}

public actor IdempotentToolOutcomeLedger {
    private let persistenceRoot: URL?
    private let fileName: String
    private var state: IdempotentToolOutcomeState
    private var epoch: UInt64 = 0
    private var inFlight: [String: Task<ToolOutcomeRecord, any Error>] = [:]

    public init(
        maxEntries: Int = 1024,
        persistenceRoot: URL? = nil,
        fileName: String = "tool-outcomes.json"
    ) throws(SessionFileError) {
        if let persistenceRoot {
            guard SessionSecureFileIO.isSafeRelativePath(fileName), !fileName.contains("/") else {
                throw .invalidPath(fileName)
            }
            self.persistenceRoot = try SessionSecureFileIO.ensureDirectory(at: persistenceRoot)
        } else {
            self.persistenceRoot = nil
        }
        self.fileName = fileName
        self.state = IdempotentToolOutcomeState(maxEntries: maxEntries)
    }

    public func loadFromDisk() throws(SessionFileError) {
        guard let persistenceRoot else { return }
        let data: Data
        do {
            data = try SessionSecureFileIO.readRegularFile(
                root: persistenceRoot,
                relativePath: fileName,
                maxBytes: 8 * 1024 * 1024
            )
        } catch .fileNotFound {
            return
        }
        do {
            let decoded = try JSONDecoder().decode(IdempotentToolOutcomeState.self, from: data)
            self.epoch &+= 1
            self.state = decoded
        } catch {
            throw .ioFailure("Failed decoding tool outcomes ledger: \(error.localizedDescription)")
        }
    }

    public func executeOnce(
        toolCallId: String,
        toolName: String,
        metadata: [String: String] = [:],
        operation: @escaping @Sendable () async throws -> (output: String, isError: Bool),
        afterExecute: (@Sendable (ToolExecutionResolution) async -> Void)? = nil
    ) async throws -> ToolExecutionResolution {
        if let cached = state.lookup(toolCallId) {
            let resolution = ToolExecutionResolution(outcome: cached, wasReplayed: true)
            if let afterExecute { await afterExecute(resolution) }
            return resolution
        }
        if let existingTask = inFlight[toolCallId] {
            let outcome = try await withTaskCancellationHandler {
                try await existingTask.value
            } onCancel: {
                existingTask.cancel()
            }
            let resolution = ToolExecutionResolution(outcome: outcome, wasReplayed: true)
            if let afterExecute { await afterExecute(resolution) }
            return resolution
        }
        let callEpoch = epoch
        let task = Task<ToolOutcomeRecord, any Error> {
            let result = try await operation()
            return ToolOutcomeRecord(
                toolCallId: toolCallId,
                toolName: toolName,
                output: result.output,
                isError: result.isError,
                metadata: metadata
            )
        }
        inFlight[toolCallId] = task
        do {
            let outcome = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                task.cancel()
            }
            inFlight.removeValue(forKey: toolCallId)
            guard callEpoch == epoch else {
                throw CancellationError()
            }
            var nextState = state
            nextState.record(outcome)
            try persistState(nextState)
            state = nextState
            let resolution = ToolExecutionResolution(outcome: outcome, wasReplayed: false)
            if let afterExecute { await afterExecute(resolution) }
            return resolution
        } catch {
            inFlight.removeValue(forKey: toolCallId)
            throw error
        }
    }

    public func lookup(_ toolCallId: String) -> ToolOutcomeRecord? {
        state.lookup(toolCallId)
    }

    public func recordOutcome(_ outcome: ToolOutcomeRecord) throws(SessionFileError) {
        var nextState = state
        nextState.record(outcome)
        try persistState(nextState)
        state = nextState
    }

    public func count() -> Int {
        state.entries.count
    }

    public func clear() throws(SessionFileError) {
        let nextState = IdempotentToolOutcomeState(maxEntries: state.maxEntries)
        try persistState(nextState)
        epoch &+= 1
        state = nextState
    }
}

private extension IdempotentToolOutcomeLedger {
    func persistState(_ candidate: IdempotentToolOutcomeState) throws(SessionFileError) {
        guard let persistenceRoot else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data: Data
        do {
            data = try encoder.encode(candidate)
        } catch {
            throw .ioFailure("Failed encoding tool outcomes ledger: \(error.localizedDescription)")
        }
        try SessionSecureFileIO.writeAtomicFile(
            root: persistenceRoot,
            relativePath: fileName,
            data: data
        )
    }
}
