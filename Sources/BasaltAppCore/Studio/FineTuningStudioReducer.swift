import BasaltCore
import Foundation

public struct FineTuningModelSpec: Sendable, Codable, Equatable {
    public var id: String
    public var parametersBillions: Double
    public var bitsPerWeight: Double

    public static let defaultModel = FineTuningModelSpec(
        id: "mlx-community/gemma-4-12B-it-qat-4bit",
        parametersBillions: 7.0,
        bitsPerWeight: 4.0
    )

    public init(id: String, parametersBillions: Double, bitsPerWeight: Double) {
        self.id = id
        self.parametersBillions = parametersBillions
        self.bitsPerWeight = bitsPerWeight
    }
}

public struct FineTuningStudioState: Sendable, Equatable {
    public var workspaceMode: UIExperienceMode
    public var modelId: String
    public var modelParametersBillions: Double
    public var baseBitsPerWeight: Double
    public var method: FineTuningMethod
    public var preset: StudioPreset
    public var hyperparameters: StudioHyperparameters
    public var corpus: CorpusSourceMix
    public var hardware: FineTuningHardwareProfile
    public var estimate: FineTuningEstimate?
    public var normalizedCorpus: CorpusSourceMix?
    public var validationError: FineTuningValidationError?
    public var preparedPlan: FineTuningPlan?
    public var remoteSubmissionAvailable: Bool = true
    public var isSubmitting: Bool = false
    public var requestGeneration: UInt64 = 0
    public var activeRequestGeneration: UInt64?
    public var activeJobID: String?
    public var serverErrorKey: String?
    public var serverError: String?

    public var canAccessStudio: Bool {
        workspaceMode.policy.allows(.studio)
    }

    public var canSubmit: Bool {
        canAccessStudio
            && remoteSubmissionAvailable
            && validationError == nil
            && estimate?.fitsInUMA == true
            && !isSubmitting
            && !modelId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public func nextCorpusID(for kind: CorpusSourceKind) -> String {
        let ids = Set(corpus.entries.map(\.id))
        var suffix = 1
        while ids.contains("\(kind.rawValue)-\(suffix)") { suffix += 1 }
        return "\(kind.rawValue)-\(suffix)"
    }

    public var resourceRequest: FineTuningResourceRequest {
        FineTuningResourceRequest(
            modelParametersBillions: modelParametersBillions,
            baseBitsPerWeight: baseBitsPerWeight,
            method: method,
            hyperparameters: hyperparameters,
            hardware: hardware,
            deduplicateCorpus: corpus.deduplicate
        )
    }

    public init(
        workspaceMode: UIExperienceMode = .simple,
        model: FineTuningModelSpec = .defaultModel,
        method: FineTuningMethod = .qlora,
        preset: StudioPreset = .balanced,
        corpus: CorpusSourceMix = .defaultMix,
        hardware: FineTuningHardwareProfile = .defaultProfile
    ) {
        self.workspaceMode = workspaceMode
        self.modelId = model.id
        self.modelParametersBillions = model.parametersBillions
        self.baseBitsPerWeight = model.bitsPerWeight
        self.method = method
        self.preset = preset
        self.hyperparameters = preset.hyperparameters(for: method)
        self.corpus = corpus
        self.hardware = hardware
        FineTuningStudioReducer.recompute(&self)
    }
}

public enum FineTuningStudioAction: Sendable, Equatable {
    case setWorkspaceMode(UIExperienceMode)
    case setModel(id: String, parametersBillions: Double, bitsPerWeight: Double)
    case setAvailableUMAGiB(Double)
    case selectMethod(FineTuningMethod)
    case selectPreset(StudioPreset)
    case updateHyperparameters(StudioHyperparameters)
    case setCorpusWeight(id: String, weight: Double)
    case setCorpusLocator(id: String, locator: String)
    case addCorpusEntry(CorpusSourceEntry)
    case removeCorpusEntry(id: String)
    case setDeduplicate(Bool)
    case setLeanMathRepoEnabled(Bool, locator: String = CorpusSourceKind.leanMathRepo.defaultLocator)
    case normalizeCorpus
    case validateAndSubmit
    case submissionSucceeded(jobID: String, generation: UInt64)
    case submissionFailed(errorKey: String, detail: String?, generation: UInt64)
    case cancelActiveJob
    case resetValidation
}

public enum FineTuningStudioEffect: Sendable, Equatable {
    case submitPlan(FineTuningPlan, modelID: String, generation: UInt64)
    case cancelJob(String)
}

public struct FineTuningStudioClient: Sendable {
    public var submitPlan: @Sendable (FineTuningPlan, String) async throws -> String
    public var cancelJob: @Sendable (String) async throws -> Void

    public init(
        submitPlan: @escaping @Sendable (FineTuningPlan, String) async throws -> String,
        cancelJob: @escaping @Sendable (String) async throws -> Void
    ) {
        self.submitPlan = submitPlan
        self.cancelJob = cancelJob
    }
}

public enum FineTuningStudioReducer {
    public static func handler(
        client: FineTuningStudioClient
    ) -> @Sendable (FineTuningStudioEffect) -> EffectRun<FineTuningStudioAction> {
        { effect in
            switch effect {
            case .submitPlan(let plan, let modelID, let generation):
                .run(id: "studio-finetune-submit") { send in
                    do {
                        let jobID = try await client.submitPlan(plan, modelID)
                        if !Task.isCancelled {
                            await send(.submissionSucceeded(jobID: jobID, generation: generation))
                        }
                    } catch {
                        if !Task.isCancelled {
                            await send(.submissionFailed(
                                errorKey: "studio.finetune.error.server",
                                detail: error.localizedDescription,
                                generation: generation
                            ))
                        }
                    }
                }
            case .cancelJob(let jobID):
                .run(id: "studio-finetune-cancel") { _ in
                    try? await client.cancelJob(jobID)
                }
            }
        }
    }

    public static func reduce(_ state: inout FineTuningStudioState, _ action: FineTuningStudioAction) -> [FineTuningStudioEffect] {
        switch action {
        case .setWorkspaceMode(let mode):
            state.workspaceMode = mode
            invalidateInFlight(&state)
            if !state.canAccessStudio { state.preparedPlan = nil }
            recompute(&state)
            return []
        case .submissionSucceeded, .submissionFailed, .cancelActiveJob, .resetValidation:
            return reduceLifecycle(&state, action)
        case .validateAndSubmit:
            return submit(&state)
        default:
            guard state.canAccessStudio else { return [] }
            invalidateInFlight(&state)
            applyDraftChange(&state, action)
            state.preparedPlan = nil
            state.serverErrorKey = nil
            state.serverError = nil
            recompute(&state)
            return []
        }
    }

    private static func invalidateInFlight(_ state: inout FineTuningStudioState) {
        state.requestGeneration &+= 1
        state.activeRequestGeneration = nil
        state.isSubmitting = false
    }

    static func recompute(_ state: inout FineTuningStudioState) {
        let trimmedModel = state.modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        var firstError: FineTuningValidationError?
        if trimmedModel.isEmpty {
            firstError = .blankModelID
        }
        do {
            state.normalizedCorpus = try state.corpus.validatedAndNormalized()
        } catch {
            state.normalizedCorpus = nil
            if firstError == nil { firstError = error }
        }
        do {
            let est = try FineTuningEstimator.estimate(state.resourceRequest)
            state.estimate = est
            if firstError == nil, !est.fitsInUMA {
                firstError = .insufficientMemory(requiredGiB: est.totalRequiredGiB, availableGiB: est.usableUMAGiB)
            }
        } catch {
            state.estimate = nil
            if firstError == nil { firstError = error }
        }
        state.validationError = firstError
    }

    private static func applyDraftChange(_ state: inout FineTuningStudioState, _ action: FineTuningStudioAction) {
        switch action {
        case .setModel(let id, let paramsB, let bits):
            state.modelId = id
            state.modelParametersBillions = paramsB
            state.baseBitsPerWeight = bits
        case .setAvailableUMAGiB(let gib):
            state.hardware.availableUMAGiB = gib
        case .selectMethod(let method):
            state.method = method
            state.hyperparameters = state.preset.hyperparameters(for: method)
        case .selectPreset(let preset):
            state.preset = preset
            state.hyperparameters = preset.hyperparameters(for: state.method)
        case .updateHyperparameters(let hp):
            state.hyperparameters = hp
        default:
            applyCorpusChange(&state, action)
        }
    }

    private static func applyCorpusChange(_ state: inout FineTuningStudioState, _ action: FineTuningStudioAction) {
        switch action {
        case .setCorpusWeight(let id, let weight):
            if let index = state.corpus.entries.firstIndex(where: { $0.id == id }) {
                state.corpus.entries[index].weight = weight
            }
        case .setCorpusLocator(let id, let locator):
            if let index = state.corpus.entries.firstIndex(where: { $0.id == id }) {
                state.corpus.entries[index].locator = locator
            }
        case .addCorpusEntry(let entry):
            if !state.corpus.entries.contains(where: { $0.id == entry.id }) {
                state.corpus.entries.append(entry)
            }
        case .removeCorpusEntry(let id):
            state.corpus.entries.removeAll { $0.id == id }
        case .setDeduplicate(let enabled):
            state.corpus.deduplicate = enabled
        case .setLeanMathRepoEnabled(let enabled, let locator):
            state.corpus = state.corpus.settingLeanMathRepo(enabled: enabled, locator: locator)
        case .normalizeCorpus:
            if let normalized = try? state.corpus.normalized() {
                state.corpus = normalized
            }
        default:
            break
        }
    }

    private static func submit(_ state: inout FineTuningStudioState) -> [FineTuningStudioEffect] {
        guard state.canAccessStudio, !state.isSubmitting else { return [] }
        guard state.remoteSubmissionAvailable else {
            state.serverErrorKey = "studio.finetune.error.backendUnavailable"
            state.serverError = nil
            return []
        }
        do {
            let plan = try FineTuningEstimator.buildPlan(
                modelID: state.modelId,
                preset: state.preset,
                request: state.resourceRequest,
                corpus: state.corpus
            )
            state.requestGeneration &+= 1
            let generation = state.requestGeneration
            state.normalizedCorpus = plan.corpus
            state.estimate = plan.estimate
            state.preparedPlan = plan
            state.validationError = nil
            state.serverErrorKey = nil
            state.serverError = nil
            state.isSubmitting = true
            state.activeRequestGeneration = generation
            return [.submitPlan(plan, modelID: plan.modelID, generation: generation)]
        } catch {
            state.validationError = error
            state.preparedPlan = nil
            state.isSubmitting = false
            state.activeRequestGeneration = nil
            return []
        }
    }

    private static func reduceLifecycle(_ state: inout FineTuningStudioState, _ action: FineTuningStudioAction) -> [FineTuningStudioEffect] {
        switch action {
        case .submissionSucceeded(let jobID, let generation):
            guard state.isSubmitting, state.activeRequestGeneration == generation else { return [] }
            state.isSubmitting = false
            state.activeRequestGeneration = nil
            state.activeJobID = jobID
            state.serverErrorKey = nil
            state.serverError = nil
            return []
        case .submissionFailed(let errorKey, let detail, let generation):
            guard state.isSubmitting, state.activeRequestGeneration == generation else { return [] }
            state.isSubmitting = false
            state.activeRequestGeneration = nil
            state.serverErrorKey = errorKey
            state.serverError = detail
            return []
        case .cancelActiveJob:
            let jobID = state.activeJobID
            invalidateInFlight(&state)
            state.activeJobID = nil
            if let jobID { return [.cancelJob(jobID)] }
            return []
        case .resetValidation:
            state.serverErrorKey = nil
            state.serverError = nil
            recompute(&state)
            return []
        default:
            return []
        }
    }
}
