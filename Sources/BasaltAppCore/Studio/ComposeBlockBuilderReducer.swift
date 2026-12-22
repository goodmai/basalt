import BasaltCore
import Foundation

public enum StudioPanelTab: String, Sendable, CaseIterable, Identifiable {
    case distillation
    case composeBuilder

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .distillation: "studio.tab.distillation"
        case .composeBuilder: "studio.tab.compose_builder"
        }
    }
}

public struct ComposeBlockBuilderState: Sendable, Equatable {
    public var mode: UIExperienceMode
    public var selectedTab: StudioPanelTab
    public var pipelineName: String
    public var distillation: DistillationStudioConfig
    public var distillationError: DistillationStudioValidationError?
    public var graph: ComposeBlockGraph
    public var selectedNodeID: String?
    public var validationReport: ComposeBlockValidationReport
    public var compiledYAML: String
    public var yamlDraft: String?
    public var yamlImportError: ComposeBlockImportError?
    public var isEditingYAML = false
    public var includesDistillation = true
    public var compileError: String?
    public var promotedPreset: SimplePresetPromotionPayload?
    public var lastStatusKey: String?

    public var remoteActionsAvailable: Bool = true
    public var syncGeneration: UInt64 = 0
    public var activeSyncGeneration: UInt64?
    public var mutationGeneration: UInt64 = 0
    public var pendingPromotionGeneration: UInt64?
    public var pendingExportGeneration: UInt64?

    public var canAccessStudio: Bool { mode.policy.allows(.studio) }
    public var canEditRawYAML: Bool { mode.policy.allows(.rawCompose) }

    public func canConnect(from: String, to: String) -> Bool {
        from != to && !to.isEmpty
            && graph.nodes.contains { $0.id == from }
            && graph.nodes.contains { $0.id == to }
            && !graph.edges.contains { $0.from == from && $0.to == to }
    }

    public init(
        mode: UIExperienceMode = .advanced,
        selectedTab: StudioPanelTab = .distillation,
        pipelineName: String = "custom-compose-pipeline",
        distillation: DistillationStudioConfig = DistillationStudioConfig(),
        graph: ComposeBlockGraph = .starterTemplate,
        remoteActionsAvailable: Bool = true
    ) {
        self.mode = mode
        self.selectedTab = selectedTab
        self.pipelineName = pipelineName
        self.distillation = distillation
        self.distillationError = nil
        self.graph = graph
        self.selectedNodeID = graph.nodes.first?.id
        self.validationReport = graph.validate()
        self.compiledYAML = ""
        self.compileError = nil
        self.promotedPreset = nil
        self.lastStatusKey = nil
        self.remoteActionsAvailable = remoteActionsAvailable
        ComposeBlockBuilderReducer.recomputeValidationAndYAML(&self)
    }
}

public enum ComposeBlockBuilderAction: Sendable, Equatable {
    case setMode(UIExperienceMode)
    case selectTab(StudioPanelTab)
    case setPipelineName(String)
    case updateTeacherModel(String)
    case updateStudentModel(String)
    case updateLossWeights(kl: Double, jsd: Double, srkl: Double)
    case updateTemperature(Double)
    case updateOnPolicyFraction(Double)
    case selectPHOTONMode(PHOTONCompressionMode)
    case setJEPAAlignment(Bool)
    case setSparseCopyBank(Bool)
    case selectAccelerator(ColabAccelerator)
    case updateDiLoCoInnerSteps(Int)
    case updateRemoteStatus(DiLoCoRemoteStatus)
    case requestColabSync
    case colabSyncSucceeded(DiLoCoRemoteStatus, generation: UInt64)
    case colabSyncFailed(errorKey: String, generation: UInt64)
    case addNode(ComposeBlockNode)
    case updateNodePosition(id: String, x: Double, y: Double)
    case updateNodeDetails(id: String, label: String, modelOrRef: String)
    case setNodeThinking(id: String, enabled: Bool?)
    case selectNode(String?)
    case removeNode(id: String)
    case addEdge(ComposeBlockEdge)
    case removeEdge(id: String)
    case validateGraph
    case compileYAML
    case editYAML(String)
    case acceptYAML(ComposeBlockDocument, generation: UInt64)
    case yamlImportFailed(ComposeBlockImportError, generation: UInt64)
    case leaveYAML
    case requestPromoteToSimple(presetID: String, displayName: String)
    case promotionSucceeded(SimplePresetPromotionPayload, generation: UInt64)
    case promotionFailed(errorKey: String, generation: UInt64)
    case requestExportRawYAML
    case yamlExportSucceeded(generation: UInt64)
    case yamlExportFailed(errorKey: String, generation: UInt64)
    case clearPromotion
    case loadStarterTemplate
}

public enum ComposeBlockBuilderEffect: Sendable, Equatable {
    case syncColabStatus(DistillationStudioConfig, generation: UInt64)
    case persistPromotedPreset(SimplePresetPromotionPayload, generation: UInt64)
    case exportCompiledYAML(String, generation: UInt64)
}

public struct ComposeBlockBuilderClient: Sendable {
    public var syncColab: @Sendable (DistillationStudioConfig) async throws -> DiLoCoRemoteStatus
    public var promotePreset: @Sendable (SimplePresetPromotionPayload) async throws -> Void
    public var exportYAML: @Sendable (String) async throws -> Void

    public init(
        syncColab: @escaping @Sendable (DistillationStudioConfig) async throws -> DiLoCoRemoteStatus,
        promotePreset: @escaping @Sendable (SimplePresetPromotionPayload) async throws -> Void,
        exportYAML: @escaping @Sendable (String) async throws -> Void
    ) {
        self.syncColab = syncColab
        self.promotePreset = promotePreset
        self.exportYAML = exportYAML
    }
}

public enum ComposeBlockBuilderReducer {
    public static func reduce(
        _ state: inout ComposeBlockBuilderState,
        _ action: ComposeBlockBuilderAction
    ) -> [ComposeBlockBuilderEffect] {
        if case .setMode(let mode) = action {
            state.mode = mode
            state.compileError = nil
            invalidatePendingEffects(&state)
            return []
        }
        guard state.canAccessStudio else {
            switch action {
            case .acceptYAML, .yamlImportFailed, .promotionSucceeded, .promotionFailed,
                 .yamlExportSucceeded, .yamlExportFailed, .colabSyncSucceeded, .colabSyncFailed:
                return []
            default:
                state.compileError = "studio.error.mode_required"
                return []
            }
        }
        if reduceYAML(&state, action) { return [] }
        if let effects = reduceNavigation(&state, action) { return effects }
        if let effects = reduceDistillation(&state, action) { return effects }
        if let effects = reduceGraph(&state, action) { return effects }
        return reduceCompilation(&state, action)
    }

    public static func handler(
        client: ComposeBlockBuilderClient
    ) -> @Sendable (ComposeBlockBuilderEffect) -> EffectRun<ComposeBlockBuilderAction> {
        { effect in
            switch effect {
            case .syncColabStatus(let config, let generation):
                .run(id: "studio-colab-sync") { send in
                    do {
                        let status = try await client.syncColab(config)
                        if !Task.isCancelled { await send(.colabSyncSucceeded(status, generation: generation)) }
                    } catch {
                        if !Task.isCancelled { await send(.colabSyncFailed(errorKey: "studio.colab.error.sync_failed", generation: generation)) }
                    }
                }
            case .persistPromotedPreset(let payload, let generation):
                .run(id: "studio-promote-preset") { send in
                    do {
                        try await client.promotePreset(payload)
                        if !Task.isCancelled { await send(.promotionSucceeded(payload, generation: generation)) }
                    } catch {
                        if !Task.isCancelled { await send(.promotionFailed(errorKey: "studio.error.promote_failed", generation: generation)) }
                    }
                }
            case .exportCompiledYAML(let yaml, let generation):
                .run(id: "studio-export-yaml") { send in
                    do {
                        try await client.exportYAML(yaml)
                        if !Task.isCancelled { await send(.yamlExportSucceeded(generation: generation)) }
                    } catch {
                        if !Task.isCancelled { await send(.yamlExportFailed(errorKey: "studio.error.export_failed", generation: generation)) }
                    }
                }
            }
        }
    }

    static func invalidatePendingEffects(_ state: inout ComposeBlockBuilderState) {
        state.syncGeneration &+= 1
        state.activeSyncGeneration = nil
        advanceRevision(&state)
    }

    static func advanceRevision(_ state: inout ComposeBlockBuilderState) {
        if state.isEditingYAML, state.yamlDraft?.utf8.elementsEqual(state.compiledYAML.utf8) == true {
            state.yamlDraft = nil
        }
        state.mutationGeneration &+= 1
        state.pendingPromotionGeneration = nil
        state.pendingExportGeneration = nil
        state.isEditingYAML = false
        state.yamlImportError = nil
        state.lastStatusKey = nil
    }
}

extension ComposeBlockBuilderReducer {
    static func recomputeValidationAndYAML(_ state: inout ComposeBlockBuilderState) {
        let report = state.graph.validate()
        state.validationReport = report
        guard report.isValid else {
            state.compiledYAML = ""
            state.compileError = "studio.error.graph_invalid"
            return
        }
        do {
            let config = state.includesDistillation ? state.distillation : nil
            state.compiledYAML = try state.graph.compileComposeV3YAML(name: state.pipelineName, distillation: config)
            state.compileError = nil
        } catch {
            state.compiledYAML = ""
            state.compileError = errorKey(for: error)
        }
    }

    private static func reduceNavigation(
        _ state: inout ComposeBlockBuilderState,
        _ action: ComposeBlockBuilderAction
    ) -> [ComposeBlockBuilderEffect]? {
        switch action {
        case .selectNode(let id):
            state.selectedNodeID = id
            return []
        case .selectTab(let tab):
            state.selectedTab = tab
            return []
        case .setPipelineName(let name):
            advanceRevision(&state)
            state.pipelineName = name
            recomputeValidationAndYAML(&state)
            return []
        case .clearPromotion:
            state.promotedPreset = nil
            state.lastStatusKey = nil
            return []
        case .loadStarterTemplate:
            advanceRevision(&state)
            state.includesDistillation = true
            state.graph = .starterTemplate
            state.selectedNodeID = state.graph.nodes.first?.id
            state.promotedPreset = nil
            state.lastStatusKey = "studio.status.template_loaded"
            recomputeValidationAndYAML(&state)
            return []
        default:
            return nil
        }
    }
}

extension ComposeBlockBuilderReducer {
    private static func reduceDistillation(
        _ state: inout ComposeBlockBuilderState,
        _ action: ComposeBlockBuilderAction
    ) -> [ComposeBlockBuilderEffect]? {
        var candidate = state.distillation
        switch action {
        case .requestColabSync:
            return commitColabSync(&state)
        case .updateRemoteStatus(let status):
            candidate.colab.remoteStatus = status
            applyValidatedDistillation(&state, candidate: candidate, includeSettings: false)
            return []
        case .colabSyncSucceeded(let status, let generation):
            return handleColabSyncSucceeded(&state, status: status, generation: generation)
        case .colabSyncFailed(let errorKey, let generation):
            return handleColabSyncFailed(&state, errorKey: errorKey, generation: generation)
        default:
            guard applyDistillationField(&candidate, action: action) else { return nil }
            applyValidatedDistillation(&state, candidate: candidate, includeSettings: true)
            return []
        }
    }

    private static func applyDistillationField(
        _ candidate: inout DistillationStudioConfig,
        action: ComposeBlockBuilderAction
    ) -> Bool {
        switch action {
        case .updateTeacherModel(let value): candidate.teacherModel = value
        case .updateStudentModel(let value): candidate.studentModel = value
        case .updateLossWeights(let kl, let jsd, let srkl):
            candidate.objective.lossWeights = DistillationLossWeights(kl: kl, jsd: jsd, srkl: srkl)
        case .updateTemperature(let value): candidate.objective.temperature = value
        case .updateOnPolicyFraction(let value): candidate.objective.onPolicyFraction = value
        case .selectPHOTONMode(let mode): candidate.features.photonMode = mode
        case .setJEPAAlignment(let enabled): candidate.features.jepaAlignmentEnabled = enabled
        case .setSparseCopyBank(let enabled): candidate.features.sparseCopyBankEnabled = enabled
        case .selectAccelerator(let accelerator):
            selectAccelerator(accelerator, in: &candidate)
        case .updateDiLoCoInnerSteps(let steps): candidate.colab.dilocoInnerSteps = steps
        default: return false
        }
        return true
    }

    private static func handleColabSyncSucceeded(
        _ state: inout ComposeBlockBuilderState,
        status: DiLoCoRemoteStatus,
        generation: UInt64
    ) -> [ComposeBlockBuilderEffect] {
        guard state.activeSyncGeneration == generation else { return [] }
        state.activeSyncGeneration = nil
        var candidate = state.distillation
        candidate.colab.remoteStatus = status
        applyValidatedDistillation(&state, candidate: candidate, includeSettings: false)
        if state.distillationError == nil { state.lastStatusKey = "studio.colab.status.synced" }
        return []
    }

    private static func handleColabSyncFailed(
        _ state: inout ComposeBlockBuilderState,
        errorKey: String,
        generation: UInt64
    ) -> [ComposeBlockBuilderEffect] {
        guard state.activeSyncGeneration == generation else { return [] }
        state.activeSyncGeneration = nil
        state.distillation.colab.remoteStatus.phase = .failed
        state.lastStatusKey = nil
        state.compileError = errorKey
        return []
    }

    private static func applyValidatedDistillation(
        _ state: inout ComposeBlockBuilderState,
        candidate: DistillationStudioConfig,
        includeSettings: Bool
    ) {
        do {
            try candidate.validate()
            if includeSettings { invalidatePendingEffects(&state) }
            state.distillation = candidate
            state.distillationError = nil
            if includeSettings { state.includesDistillation = true }
            recomputeValidationAndYAML(&state)
        } catch {
            state.distillationError = error
        }
    }

    private static func commitColabSync(_ state: inout ComposeBlockBuilderState) -> [ComposeBlockBuilderEffect] {
        guard state.remoteActionsAvailable else {
            state.compileError = "studio.error.backend_unavailable"
            return []
        }
        do {
            try state.distillation.validate()
            state.distillationError = nil
            state.syncGeneration &+= 1
            let generation = state.syncGeneration
            state.activeSyncGeneration = generation
            state.compileError = nil
            state.lastStatusKey = "studio.colab.status.syncing"
            return [.syncColabStatus(state.distillation, generation: generation)]
        } catch {
            state.distillationError = error
            return []
        }
    }
}

private extension ComposeBlockBuilderReducer {
    static func reduceGraph(
        _ state: inout ComposeBlockBuilderState,
        _ action: ComposeBlockBuilderAction
    ) -> [ComposeBlockBuilderEffect]? {
        switch action {
        case .addNode(let node):
            state.graph.nodes.append(node)
            state.selectedNodeID = node.id
        case .updateNodePosition(let id, let x, let y):
            if let idx = state.graph.nodes.firstIndex(where: { $0.id == id }), x.isFinite, y.isFinite {
                state.graph.nodes[idx].x = x
                state.graph.nodes[idx].y = y
            }
        case .updateNodeDetails(let id, let label, let modelOrRef):
            if let idx = state.graph.nodes.firstIndex(where: { $0.id == id }) {
                state.graph.nodes[idx].label = label
                state.graph.nodes[idx].modelOrRef = modelOrRef
            }
        case .setNodeThinking(let id, let enabled):
            guard let idx = state.graph.nodes.firstIndex(where: { $0.id == id }),
                  state.graph.nodes[idx].kind.composeStepType == .model,
                  state.graph.nodes[idx].enableThinking != enabled else { return [] }
            state.graph.nodes[idx].enableThinking = enabled
        case .removeNode(let id):
            state.graph.nodes.removeAll { $0.id == id }
            state.graph.edges.removeAll { $0.from == id || $0.to == id }
            if state.selectedNodeID == id {
                state.selectedNodeID = state.graph.nodes.first?.id
            }
        case .addEdge(let edge):
            guard state.canConnect(from: edge.from, to: edge.to) else { return [] }
            state.graph.edges.append(edge)
        case .removeEdge(let id):
            state.graph.edges.removeAll { $0.id == id }
        default:
            return nil
        }
        advanceRevision(&state)
        recomputeValidationAndYAML(&state)
        return []
    }

    static func reduceCompilation(
        _ state: inout ComposeBlockBuilderState,
        _ action: ComposeBlockBuilderAction
    ) -> [ComposeBlockBuilderEffect] {
        switch action {
        case .validateGraph:
            state.validationReport = state.graph.validate()
            state.lastStatusKey = state.validationReport.isValid ? "studio.status.graph_valid" : nil
            return []
        case .compileYAML:
            recomputeValidationAndYAML(&state)
            if state.compileError == nil { state.lastStatusKey = "studio.status.yaml_compiled" }
            return []
        case .requestPromoteToSimple(let presetID, let displayName):
            return promote(&state, presetID: presetID, displayName: displayName)
        case .promotionSucceeded(let payload, let generation):
            guard state.pendingPromotionGeneration == generation else { return [] }
            state.pendingPromotionGeneration = nil
            state.promotedPreset = payload
            state.compileError = nil
            state.lastStatusKey = "studio.status.promoted"
            return []
        case .promotionFailed(let errorKey, let generation):
            guard state.pendingPromotionGeneration == generation else { return [] }
            state.pendingPromotionGeneration = nil
            state.lastStatusKey = nil
            state.compileError = errorKey
            return []
        case .requestExportRawYAML:
            return exportRawYAML(&state)
        case .yamlExportSucceeded(let generation):
            guard state.pendingExportGeneration == generation else { return [] }
            state.pendingExportGeneration = nil
            state.compileError = nil
            state.lastStatusKey = "studio.status.yaml_exported"
            return []
        case .yamlExportFailed(let errorKey, let generation):
            guard state.pendingExportGeneration == generation else { return [] }
            state.pendingExportGeneration = nil
            state.lastStatusKey = nil
            state.compileError = errorKey
            return []
        default:
            return []
        }
    }

    static func exportRawYAML(_ state: inout ComposeBlockBuilderState) -> [ComposeBlockBuilderEffect] {
        guard state.canEditRawYAML else {
            state.compileError = "studio.error.pro_required"
            return []
        }
        guard state.remoteActionsAvailable else {
            state.compileError = "studio.error.backend_unavailable"
            return []
        }
        recomputeValidationAndYAML(&state)
        guard state.compileError == nil, !state.compiledYAML.isEmpty else { return [] }
        state.mutationGeneration &+= 1
        let generation = state.mutationGeneration
        state.pendingExportGeneration = generation
        state.lastStatusKey = "studio.status.exporting"
        return [.exportCompiledYAML(state.compiledYAML, generation: generation)]
    }

    static func promote(
        _ state: inout ComposeBlockBuilderState,
        presetID: String,
        displayName: String
    ) -> [ComposeBlockBuilderEffect] {
        guard state.remoteActionsAvailable else {
            state.compileError = "studio.error.backend_unavailable"
            return []
        }
        do {
            let payload = try state.graph.promoteToSimple(
                presetID: presetID,
                displayName: displayName,
                distillation: state.includesDistillation ? state.distillation : nil
            )
            state.mutationGeneration &+= 1
            let generation = state.mutationGeneration
            state.pendingPromotionGeneration = generation
            state.compileError = nil
            state.lastStatusKey = "studio.status.promoting"
            return [.persistPromotedPreset(payload, generation: generation)]
        } catch {
            state.compileError = errorKey(for: error)
            return []
        }
    }

    static func errorKey(for error: ComposeBlockCompileError) -> String {
        switch error {
        case .validationFailed, .containsSecret: "studio.error.graph_invalid"
        case .missingOutputNode: "studio.error.missing_output"
        case .missingModelNode: "studio.error.missing_model"
        case .invalidNodeReference: "studio.error.invalid_node_ref"
        case .invalidPresetMetadata: "studio.error.preset_metadata"
        case .invalidDistillation: "studio.error.distillation_invalid"
        }
    }
}
