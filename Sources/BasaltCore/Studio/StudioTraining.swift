import Foundation

public struct StudioTrainingRecipe: Codable, Equatable, Sendable {
    public let modelID: String
    public let method: FineTuningMethod
    public let hyperparameters: StudioHyperparameters
    public let corpus: CorpusSourceMix

    public init(modelID: String, method: FineTuningMethod, hyperparameters: StudioHyperparameters, corpus: CorpusSourceMix) {
        self.modelID = modelID
        self.method = method
        self.hyperparameters = hyperparameters
        self.corpus = corpus
    }
}

public struct StudioCorpusCounts: Equatable, Sendable {
    public let accepted: Int
    public let malformed: Int
    public let duplicates: Int
    public let filtered: Int
    public let trainCount: Int
    public let validationCount: Int

    public init(accepted: Int, malformed: Int, duplicates: Int, filtered: Int, trainCount: Int, validationCount: Int) {
        self.accepted = accepted
        self.malformed = malformed
        self.duplicates = duplicates
        self.filtered = filtered
        self.trainCount = trainCount
        self.validationCount = validationCount
    }
}

public struct StudioInspection: Codable, Equatable, Sendable {
    public let recipe: StudioTrainingRecipe
    public let sessionID: String
    public let fingerprint: String
    public let tokenizerRevision: String
    public let accepted: Int
    public let malformed: Int
    public let duplicates: Int
    public let filtered: Int
    public let trainCount: Int
    public let validationCount: Int
    public let histogram: [Int]

    public init(
        recipe: StudioTrainingRecipe, sessionID: String, fingerprint: String,
        tokenizerRevision: String, counts: StudioCorpusCounts, histogram: [Int]
    ) {
        self.recipe = recipe
        self.sessionID = sessionID
        self.fingerprint = fingerprint
        self.tokenizerRevision = tokenizerRevision
        accepted = counts.accepted
        malformed = counts.malformed
        duplicates = counts.duplicates
        filtered = counts.filtered
        trainCount = counts.trainCount
        validationCount = counts.validationCount
        self.histogram = histogram
    }
}

public struct StudioStart: Codable, Equatable, Sendable {
    public let recipe: StudioTrainingRecipe
    public let fingerprint: String
    public let requestID: String
    public let sessionID: String

    public init(recipe: StudioTrainingRecipe, fingerprint: String, requestID: String, sessionID: String) {
        self.recipe = recipe
        self.fingerprint = fingerprint
        self.requestID = requestID
        self.sessionID = sessionID
    }
}

public enum StudioJobPhase: String, Codable, Equatable, Sendable {
    case queued, running, cancelling, cancelled, failed, succeeded

    public var isTerminal: Bool {
        switch self {
        case .cancelled, .failed, .succeeded: true
        case .queued, .running, .cancelling: false
        }
    }
}

public enum StudioFailureCode: String, Codable, Equatable, Sendable {
    case invalidInput, unavailable, stale, busy, training, storage, cancelled
}

public struct StudioJobEvent: Codable, Equatable, Sendable {
    public let sequence: Int
    public let step: Int
    public let loss: Double?
    public let elapsedSeconds: Double
    public let phase: StudioJobPhase

    public init(sequence: Int, step: Int, loss: Double?, elapsedSeconds: Double, phase: StudioJobPhase) {
        self.sequence = sequence
        self.step = step
        self.loss = loss
        self.elapsedSeconds = elapsedSeconds
        self.phase = phase
    }
}

public struct StudioJobSnapshot: Codable, Equatable, Sendable {
    public let jobID: String
    public let requestID: String
    public let sessionID: String
    public let phase: StudioJobPhase
    public let sequence: Int
    public let step: Int
    public let totalSteps: Int
    public let loss: Double?
    public let elapsedSeconds: Double
    public let artifactID: String?
    public let failure: StudioFailureCode?
    public let events: [StudioJobEvent]

    public init(
        jobID: String, start: StudioStart, latest: StudioJobEvent,
        artifactID: String?, failure: StudioFailureCode?, events: [StudioJobEvent]
    ) {
        self.jobID = jobID
        requestID = start.requestID
        sessionID = start.sessionID
        phase = latest.phase
        sequence = latest.sequence
        step = latest.step
        totalSteps = start.recipe.hyperparameters.steps
        loss = latest.loss
        elapsedSeconds = latest.elapsedSeconds
        self.artifactID = artifactID
        self.failure = failure
        self.events = events
    }
}
