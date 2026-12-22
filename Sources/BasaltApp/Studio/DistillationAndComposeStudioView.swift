import BasaltAppCore
import BasaltCore
import SwiftUI

public typealias ComposeBlockBuilderStore = Store<
    ComposeBlockBuilderState,
    ComposeBlockBuilderAction,
    ComposeBlockBuilderEffect
>

public struct DistillationAndComposeStudioView: View {
    let store: ComposeBlockBuilderStore

    let model: AppModel?
    public init(store: ComposeBlockBuilderStore, model: AppModel? = nil) {
        self.store = store
        self.model = model
    }

    public var body: some View {
        let state = store.state
        Group {
            if state.canAccessStudio {
                VStack(alignment: .leading, spacing: 14) {
                    headerBar(state)
                    if !state.remoteActionsAvailable && (!state.canEditRawYAML || state.selectedTab == .distillation) {
                        Label(LocalizedStringKey("studio.preview.localOnly"), systemImage: "info.circle")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if !state.isEditingYAML, let statusKey = state.lastStatusKey {
                        Label(LocalizedStringKey(statusKey), systemImage: "checkmark.circle.fill")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.green)
                    }
                    if !state.isEditingYAML, let errorKey = state.compileError {
                        Label(LocalizedStringKey(errorKey), systemImage: "exclamationmark.triangle.fill")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.red)
                    }
                    switch state.selectedTab {
                    case .distillation:
                        if state.isEditingYAML { Text("compose.review.locked") }
                        DistillationStudioPanelView(store: store).disabled(state.isEditingYAML)
                    case .composeBuilder:
                        ComposeBlockCanvasPanelView(store: store, model: model)
                    }
                }
                .padding(18)
            } else {
                ContentUnavailableView(
                    LocalizedStringKey("studio.gate.title"),
                    systemImage: "lock.shield",
                    description: Text(LocalizedStringKey("studio.gate.description"))
                )
            }
        }
        .frame(minWidth: 760, minHeight: 540)
    }

    private func headerBar(_ state: ComposeBlockBuilderState) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(LocalizedStringKey("studio.title"))
                    .font(.title2.weight(.semibold))
                Text(LocalizedStringKey("studio.subtitle"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Picker(
                LocalizedStringKey("studio.tab.picker_label"),
                selection: Binding(get: { state.selectedTab }, set: { store.send(.selectTab($0)) })
            ) {
                ForEach(StudioPanelTab.allCases) { tab in
                    Text(LocalizedStringKey(tab.titleKey)).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()
            .accessibilityLabel(Text(LocalizedStringKey("studio.tab.picker_label")))
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }
}

struct DistillationStudioPanelView: View {
    let store: ComposeBlockBuilderStore

    var body: some View {
        let state = store.state
        let config = state.distillation
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                modelPairCard(config, error: state.distillationError)
                kdAndPhotonCard(config)
                ColabConnectorCardView(store: store, config: config)
            }
        }
    }

    private func modelPairCard(
        _ config: DistillationStudioConfig,
        error: DistillationStudioValidationError?
    ) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(LocalizedStringKey("studio.distill.models_title"), systemImage: "arrow.right.arrow.left")
                .font(.headline)
            HStack(spacing: 12) {
                LabeledContent(LocalizedStringKey("studio.distill.teacher")) {
                    TextField(
                        LocalizedStringKey("studio.distill.teacher_placeholder"),
                        text: Binding(get: { config.teacherModel }, set: { store.send(.updateTeacherModel($0)) })
                    )
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel(Text(LocalizedStringKey("studio.distill.teacher")))
                }
                LabeledContent(LocalizedStringKey("studio.distill.student")) {
                    TextField(
                        LocalizedStringKey("studio.distill.student_placeholder"),
                        text: Binding(get: { config.studentModel }, set: { store.send(.updateStudentModel($0)) })
                    )
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel(Text(LocalizedStringKey("studio.distill.student")))
                }
            }
            if error != nil {
                Text(LocalizedStringKey("studio.error.distillation_invalid"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.red)
            }
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    private func kdAndPhotonCard(_ config: DistillationStudioConfig) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(LocalizedStringKey("studio.distill.kd_title"), systemImage: "slider.horizontal.3")
                .font(.headline)
            lossWeightsSection(config.objective.lossWeights)
            objectiveSlidersRow(config.objective)
            Divider()
            photonFeaturesRow(config.features)
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    private func lossWeightsSection(_ weights: DistillationLossWeights) -> some View {
        VStack(spacing: 8) {
            weightSlider(titleKey: "studio.distill.loss.kl", value: weights.kl) {
                store.send(.updateLossWeights(kl: $0, jsd: weights.jsd, srkl: weights.srkl))
            }
            weightSlider(titleKey: "studio.distill.loss.jsd", value: weights.jsd) {
                store.send(.updateLossWeights(kl: weights.kl, jsd: $0, srkl: weights.srkl))
            }
            weightSlider(titleKey: "studio.distill.loss.srkl", value: weights.srkl) {
                store.send(.updateLossWeights(kl: weights.kl, jsd: weights.jsd, srkl: $0))
            }
        }
    }

    private func objectiveSlidersRow(_ objective: DistillationObjective) -> some View {
        HStack(spacing: 16) {
            compactSlider(
                titleKey: "studio.distill.on_policy",
                value: objective.onPolicyFraction,
                range: 0 ... 1,
                step: 0.05,
                formatted: String(format: "%.0f%%", objective.onPolicyFraction * 100)
            ) { store.send(.updateOnPolicyFraction($0)) }
            compactSlider(
                titleKey: "studio.distill.temperature",
                value: objective.temperature,
                range: 0.1 ... 5.0,
                step: 0.1,
                formatted: String(format: "%.1f", objective.temperature)
            ) { store.send(.updateTemperature($0)) }
        }
    }

    private func compactSlider(
        titleKey: String,
        value: Double,
        range: ClosedRange<Double>,
        step: Double,
        formatted: String,
        onChange: @escaping @MainActor @Sendable (Double) -> Void
    ) -> some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                Text(LocalizedStringKey(titleKey)).font(.caption).foregroundStyle(.secondary)
                Slider(value: Binding(get: { value }, set: onChange), in: range, step: step)
                    .accessibilityLabel(Text(LocalizedStringKey(titleKey)))
            }
            Text(verbatim: formatted).font(.callout.monospacedDigit()).frame(width: 44, alignment: .trailing)
        }
    }

    private func photonFeaturesRow(_ features: PHOTONFeatureFlags) -> some View {
        HStack(spacing: 16) {
            Picker(
                LocalizedStringKey("studio.photon.mode_label"),
                selection: Binding(get: { features.photonMode }, set: { store.send(.selectPHOTONMode($0)) })
            ) {
                ForEach(PHOTONCompressionMode.allCases) { mode in
                    Text(LocalizedStringKey(mode.titleKey)).tag(mode)
                }
            }
            .workspaceMenu("studio.photon.mode_label", value: Text(LocalizedStringKey(features.photonMode.titleKey)))
            Toggle(
                LocalizedStringKey("studio.distill.jepa"),
                isOn: Binding(get: { features.jepaAlignmentEnabled }, set: { store.send(.setJEPAAlignment($0)) })
            )
            Toggle(
                LocalizedStringKey("studio.distill.sparse_copy"),
                isOn: Binding(get: { features.sparseCopyBankEnabled }, set: { store.send(.setSparseCopyBank($0)) })
            )
        }
    }

    private func weightSlider(
        titleKey: String,
        value: Double,
        onChange: @escaping @MainActor @Sendable (Double) -> Void
    ) -> some View {
        HStack(spacing: 12) {
            Text(LocalizedStringKey(titleKey))
                .font(.caption.weight(.medium))
                .frame(width: 72, alignment: .leading)
            Slider(
                value: Binding(get: { value }, set: onChange),
                in: 0 ... 2,
                step: 0.05
            )
            .accessibilityLabel(Text(LocalizedStringKey(titleKey)))
            Text(verbatim: String(format: "%.2f", value))
                .font(.caption.monospacedDigit())
                .frame(width: 44, alignment: .trailing)
        }
    }
}

private struct ColabConnectorCardView: View {
    let store: ComposeBlockBuilderStore
    let config: DistillationStudioConfig

    var body: some View {
        let status = config.colab.remoteStatus
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(LocalizedStringKey("studio.colab.title"), systemImage: "cloud.fill").font(.headline)
                Spacer()
                Button { store.send(.requestColabSync) } label: {
                    Label(LocalizedStringKey("studio.colab.sync"), systemImage: "arrow.clockwise")
                }
                .buttonStyle(WorkspaceActionStyle(prominent: true))
                .disabled(!store.state.remoteActionsAvailable)
                .accessibilityLabel(Text(LocalizedStringKey("studio.colab.sync")))
            }
            HStack(spacing: 16) {
                Picker(
                    LocalizedStringKey("studio.colab.accelerator"),
                    selection: Binding(get: { config.colab.accelerator }, set: { store.send(.selectAccelerator($0)) })
                ) {
                    ForEach(ColabAccelerator.allCases) { accel in
                        Text(verbatim: "\(accel.displayName) (\(accel.vramLabel))").tag(accel)
                    }
                }
                .workspaceMenu("studio.colab.accelerator", value: Text(verbatim: config.colab.accelerator.displayName))
                Stepper(
                    value: Binding(get: { config.colab.dilocoInnerSteps }, set: { store.send(.updateDiLoCoInnerSteps($0)) }),
                    in: ColabDiLoCoConfig.innerStepsRange
                ) {
                    HStack(spacing: 4) {
                        Text(LocalizedStringKey("studio.colab.diloco_steps"))
                        Text(verbatim: "\(config.colab.dilocoInnerSteps)").monospacedDigit()
                    }
                }
            }
            ProgressView(value: status.progress.fraction)
                .accessibilityLabel(Text(LocalizedStringKey("studio.colab.progress")))
            HStack(spacing: 20) {
                metricPill(labelKey: "studio.colab.phase_label", valueKey: status.phase.titleKey)
                numericMetric(labelKey: "studio.colab.vram", value: status.formattedVRAM)
                numericMetric(labelKey: "studio.colab.eta", value: status.formattedETA)
                numericMetric(labelKey: "studio.colab.workers", value: "\(status.progress.activeWorkers)")
            }
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    private func metricPill(labelKey: String, valueKey: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(LocalizedStringKey(labelKey)).font(.caption2).foregroundStyle(.secondary)
            Text(LocalizedStringKey(valueKey)).font(.caption.weight(.semibold))
        }
    }

    private func numericMetric(labelKey: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(LocalizedStringKey(labelKey)).font(.caption2).foregroundStyle(.secondary)
            Text(verbatim: value).font(.caption.weight(.semibold).monospacedDigit())
        }
    }
}

struct ComposeBlockCanvasPanelView: View {
    let store: ComposeBlockBuilderStore
    let model: AppModel?
    @State private var connectTargetID: String = ""
    @State private var presetID: String = "studio-custom-preset"
    @State private var presetDisplayName: String = "Custom Studio Pipeline"

    var body: some View {
        let state = store.state
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Group {
                    toolbar(state)
                    canvasArea(state)
                    inspectorAndValidation(state)
                }
                .disabled(state.isEditingYAML)
                yamlPreviewCard(state)
            }
        }
        .onChange(of: state.selectedNodeID) { connectTargetID = "" }
        .onChange(of: state.graph.nodes.map(\.id)) { connectTargetID = "" }
    }

    private func toolbar(_ state: ComposeBlockBuilderState) -> some View {
        HStack(spacing: 8) {
            ForEach(ComposeBlockKind.allCases) { kind in
                Button {
                    let id = nextNodeID(kind: kind, existing: state.graph.nodes)
                    let slot = ComposeCanvasLayout(state.graph.nodes).next
                    let node = ComposeBlockNode(
                        id: id,
                        kind: kind,
                        label: kind.rawValue.capitalized,
                        modelOrRef: kind == .output ? "text" : "",
                        x: slot.x, y: slot.y
                    )
                    store.send(.addNode(node))
                } label: {
                    Image(systemName: kind.symbolName)
                }
                .buttonStyle(WorkspaceActionStyle())
                .help(Text(LocalizedStringKey(kind.titleKey)))
                .accessibilityLabel(Text(LocalizedStringKey(kind.titleKey)))
            }
            Spacer()
            Button(LocalizedStringKey("studio.compose.reset")) {
                store.send(.loadStarterTemplate)
            }
            .buttonStyle(WorkspaceActionStyle())
        }
        .padding(10)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }

    private func canvasArea(_ state: ComposeBlockBuilderState) -> some View {
        let layout = ComposeCanvasLayout(state.graph.nodes)
        let cycleSet = cycleNodeIDs(state.validationReport)
        return ZStack(alignment: .topLeading) {
            Canvas { context, _ in
                for edge in state.graph.edges {
                    guard let src = layout.centers[edge.from], let dst = layout.centers[edge.to] else { continue }
                    var path = Path()
                    path.move(to: src)
                    path.addLine(to: dst)
                    let isCycle = cycleSet.contains(edge.from) && cycleSet.contains(edge.to)
                    context.stroke(path, with: .color(isCycle ? .red : .accentColor), lineWidth: isCycle ? 2.5 : 1.75)
                }
            }
            ForEach(state.graph.nodes) { node in
                nodeChip(node, selected: state.selectedNodeID == node.id, cyclic: cycleSet.contains(node.id))
                    .position(layout.centers[node.id] ?? .zero)
            }
        }
        .frame(height: layout.height)
        .background(Color(nsColor: .controlBackgroundColor), in: .rect(cornerRadius: 16))
        .overlay { RoundedRectangle(cornerRadius: 16).strokeBorder(Color(nsColor: .separatorColor), lineWidth: 1) }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text(LocalizedStringKey("studio.compose.canvas_label")))
    }

    private func nodeChip(_ node: ComposeBlockNode, selected: Bool, cyclic: Bool) -> some View {
        Button {
            store.send(.selectNode(node.id))
        } label: {
            HStack(spacing: 6) {
                Image(systemName: node.kind.symbolName)
                    .font(.caption)
                VStack(alignment: .leading, spacing: 1) {
                    Text(verbatim: node.label)
                        .font(.caption.weight(.semibold))
                        .lineLimit(1)
                    Text(verbatim: node.id)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .frame(maxWidth: 144)
            .background(
                cyclic ? Color.red.opacity(0.18) : (selected ? Color.accentColor.opacity(0.22) : Color.clear),
                in: .rect(cornerRadius: 10)
            )
            .background(Color(nsColor: .windowBackgroundColor), in: .rect(cornerRadius: 10))
            .overlay {
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(cyclic ? Color.red : (selected ? Color.accentColor : Color(nsColor: .separatorColor)), lineWidth: selected ? 1.5 : 1)
            }
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text(verbatim: "\(node.label) (\(node.kind.rawValue))"))
    }

    private func inspectorAndValidation(_ state: ComposeBlockBuilderState) -> some View {
        HStack(alignment: .top, spacing: 12) {
            ComposeBlockInspectorCard(store: store, connectTargetID: $connectTargetID)
            if state.isEditingYAML { Text("compose.review.locked").font(.callout) }
            else { ComposeBlockValidationCard(report: state.validationReport) }
        }
    }

    private func yamlPreviewCard(_ state: ComposeBlockBuilderState) -> some View {
        ComposeBlockYAMLCard(
            store: store, model: model,
            presetID: $presetID,
            presetDisplayName: $presetDisplayName
        )
    }

    private func nextNodeID(kind: ComposeBlockKind, existing: [ComposeBlockNode]) -> String {
        let taken = Set(existing.map(\.id))
        var suffix = 1
        while taken.contains("\(kind.rawValue)_\(suffix)") {
            suffix += 1
        }
        return "\(kind.rawValue)_\(suffix)"
    }

    private func cycleNodeIDs(_ report: ComposeBlockValidationReport) -> Set<String> {
        var ids: Set<String> = []
        for error in report.errors {
            if case .cycleDetected(let nodes) = error { ids.formUnion(nodes) }
        }
        return ids
    }
}

private struct ComposeBlockInspectorCard: View {
    let store: ComposeBlockBuilderStore
    @Binding var connectTargetID: String

    var body: some View {
        let state = store.state
        VStack(alignment: .leading, spacing: 8) {
            Text(LocalizedStringKey("studio.compose.inspector_title")).font(.headline)
            if let id = state.selectedNodeID,
               let node = state.graph.nodes.first(where: { $0.id == id }) {
                TextField(
                    LocalizedStringKey("studio.compose.node_label"),
                    text: Binding(get: { node.label }, set: { store.send(.updateNodeDetails(id: node.id, label: $0, modelOrRef: node.modelOrRef)) })
                )
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel(Text(LocalizedStringKey("studio.compose.node_label")))
                TextField(
                    LocalizedStringKey("studio.compose.node_ref"),
                    text: Binding(get: { node.modelOrRef }, set: { store.send(.updateNodeDetails(id: node.id, label: node.label, modelOrRef: $0)) })
                )
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel(Text(LocalizedStringKey("studio.compose.node_ref")))
                if node.kind.composeStepType == .model {
                    ComposeThinkingPicker(store: store, node: node)
                }
                connectionRow(node: node, nodes: state.graph.nodes)
            } else {
                Text(LocalizedStringKey("studio.compose.no_selection"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }

    private func connectionRow(node: ComposeBlockNode, nodes: [ComposeBlockNode]) -> some View {
        let generation = store.state.mutationGeneration
        let action = store.state.linkAction(from: node.id, to: connectTargetID)
        let valid = action != nil
        let connected = store.state.graph.edges.contains { $0.from == node.id && $0.to == connectTargetID }
        let selection = Binding(get: { valid ? connectTargetID : "" }, set: { connectTargetID = $0 })
        return HStack(spacing: 8) {
            Picker(LocalizedStringKey("studio.compose.connect_to"), selection: selection) {
                Text(LocalizedStringKey("studio.compose.select_target")).tag("")
                ForEach(nodes.filter { $0.id != node.id }) { target in
                    Text(verbatim: target.id).tag(target.id)
                }
            }
            .workspaceMenu(
                "studio.compose.connect_to", value: !valid ? Text("studio.compose.select_target") : Text(verbatim: connectTargetID)
            )
            Button(LocalizedStringKey(connected ? "compose.review.disconnect" : "studio.compose.connect")) {
                guard store.state.mutationGeneration == generation, let action,
                      action == store.state.linkAction(from: node.id, to: connectTargetID) else { return }
                store.send(action)
                connectTargetID = ""
            }
            .accessibilityLabel(Text(LocalizedStringKey(connected ? "compose.review.disconnect" : "studio.compose.connect")))
            .accessibilityValue(Text(verbatim: node.id + " → " + connectTargetID))
            .disabled(!valid)
            .keyboardShortcut("l", modifiers: [.command, .shift])
            .buttonStyle(WorkspaceActionStyle())
            Button(role: .destructive) {
                connectTargetID = ""
                store.send(.removeNode(id: node.id))
            } label: {
                Image(systemName: "trash")
            }
            .buttonStyle(WorkspaceActionStyle())
            .accessibilityLabel(Text(LocalizedStringKey("studio.compose.remove_node")))
        }
    }
}

private struct ComposeBlockValidationCard: View {
    let report: ComposeBlockValidationReport

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(LocalizedStringKey("studio.compose.validation_title")).font(.headline)
                Spacer()
                Text(verbatim: "\(report.orderedNodeIDs.count)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            if report.isValid && report.warnings.isEmpty {
                Label("studio.status.graph_valid", systemImage: "checkmark.seal.fill").font(.caption)
            }
            if report.isValid {
                Text("compose.review.order").font(.callout.weight(.medium))
                Text(verbatim: report.orderedNodeIDs.joined(separator: " → "))
                    .font(.callout.monospaced()).textSelection(.enabled)
            }
            ForEach(Array(report.errors.enumerated()), id: \.offset) { _, error in
                Text(verbatim: "\(error)").font(.caption2.monospaced()).foregroundStyle(.red)
            }
            ForEach(Array(report.warnings.enumerated()), id: \.offset) { _, warning in
                Text(verbatim: "\(warning)").font(.caption2.monospaced()).foregroundStyle(.orange)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }
}

private struct ComposeBlockYAMLCard: View {
    let store: ComposeBlockBuilderStore
    let model: AppModel?
    @Binding var presetID: String
    @Binding var presetDisplayName: String

    var body: some View {
        let state = store.state
        VStack(alignment: .leading, spacing: 8) {
            if !state.isEditingYAML {
                HStack(spacing: 10) {
                    TextField(LocalizedStringKey("studio.compose.preset_id"), text: $presetID)
                        .textFieldStyle(.roundedBorder)
                        .accessibilityLabel(Text("studio.compose.preset_id"))
                    TextField(LocalizedStringKey("studio.compose.preset_name"), text: $presetDisplayName)
                        .textFieldStyle(.roundedBorder)
                        .accessibilityLabel(Text("studio.compose.preset_name"))
                    SimpleComposeControl(model: model, state: state, name: presetID, title: presetDisplayName)
                    if state.canEditRawYAML && state.remoteActionsAvailable {
                        Button("studio.compose.export_raw") { store.send(.requestExportRawYAML) }
                    }
                }
            }
            ComposeYAMLPanel(store: store, model: model, workstation: false)
        }
        .padding(12)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }
}
