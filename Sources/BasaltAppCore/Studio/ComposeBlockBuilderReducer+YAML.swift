import BasaltCore

extension ComposeBlockBuilderReducer {
    static func reduceYAML(_ state: inout ComposeBlockBuilderState, _ action: ComposeBlockBuilderAction) -> Bool {
        switch action {
        case .editYAML(let source):
            guard state.canEditRawYAML else {
                state.compileError = "studio.error.pro_required"
                return true
            }
            invalidatePendingEffects(&state)
            state.yamlDraft = source
            state.isEditingYAML = true
        case .yamlImportFailed(let problem, let generation):
            guard state.canEditRawYAML, state.isEditingYAML, state.mutationGeneration == generation else { return true }
            state.yamlImportError = problem
        case .acceptYAML(let document, let generation):
            guard state.canEditRawYAML, state.isEditingYAML, state.mutationGeneration == generation,
                  let draft = state.yamlDraft, draft.utf8.elementsEqual(document.yaml.utf8) else { return true }
            invalidatePendingEffects(&state)
            state.yamlDraft = nil
            state.graph = preservingLayout(document.graph, from: state.graph)
            state.pipelineName = document.name
            state.selectedNodeID = state.graph.nodes.first?.id
            state.includesDistillation = document.distillation != nil
            if var distillation = document.distillation {
                distillation.colab.remoteStatus = state.distillation.colab.remoteStatus
                let accelerator = distillation.colab.accelerator
                selectAccelerator(accelerator, in: &distillation)
                state.distillation = distillation
            }
            state.distillationError = nil
            state.promotedPreset = nil
            state.validationReport = state.graph.validate()
            state.compiledYAML = document.yaml
            state.compileError = nil
        case .leaveYAML:
            if state.isEditingYAML { advanceRevision(&state) }
        case .selectTab:
            return false
        case .setPipelineName, .loadStarterTemplate, .addNode, .removeNode, .addEdge, .removeEdge,
             .updateNodePosition, .updateNodeDetails, .setNodeThinking:
            guard state.isEditingYAML else { return false }
            state.mutationGeneration &+= 1
        default:
            return state.isEditingYAML
        }
        return true
    }

    static func selectAccelerator(_ accelerator: ColabAccelerator, in config: inout DistillationStudioConfig) {
        config.colab.accelerator = accelerator
        config.colab.remoteStatus.totalVRAMGiB = Double(accelerator.vramGiB)
        config.colab.remoteStatus.usedVRAMGiB = min(
            config.colab.remoteStatus.usedVRAMGiB, config.colab.remoteStatus.totalVRAMGiB
        )
    }

    private static func preservingLayout(_ graph: ComposeBlockGraph, from old: ComposeBlockGraph) -> ComposeBlockGraph {
        let prior = Dictionary(old.nodes.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        var updated = graph
        for index in updated.nodes.indices {
            let node = updated.nodes[index]
            guard let match = prior[node.id], match.kind == node.kind, match.x.isFinite, match.y.isFinite else { continue }
            updated.nodes[index].label = match.label
            updated.nodes[index].x = match.x
            updated.nodes[index].y = match.y
            if node.kind == .guardrail, match.modelOrRef == "default-policy" {
                updated.nodes[index].modelOrRef = match.modelOrRef
            }
        }
        return updated
    }
}
