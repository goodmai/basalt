import AppKit
import BasaltAppCore
import BasaltCore
import SwiftUI

struct ComposeThinkingPicker: View {
    let store: ComposeBlockBuilderStore
    let node: ComposeBlockNode

    var body: some View {
        let revision = store.state.mutationGeneration
        let key = node.enableThinking.map { $0 ? "studio.compose.enabled" : "studio.compose.disabled" } ?? "studio.compose.inherit"
        let selection = Binding(get: { node.enableThinking }, set: {
            guard store.state.mutationGeneration == revision, store.state.selectedNodeID == node.id else { return }
            store.send(.setNodeThinking(id: node.id, enabled: $0))
        })
        Picker("studio.compose.thinking", selection: selection) {
            Text("studio.compose.inherit").tag(Bool?.none)
            Text("studio.compose.enabled").tag(Bool?.some(true))
            Text("studio.compose.disabled").tag(Bool?.some(false))
        }
        .workspaceMenu("studio.compose.thinking", value: Text(LocalizedStringKey(key)))
    }
}

struct ComposeYAMLPanel: View {
    let store: ComposeBlockBuilderStore
    let model: AppModel?
    let workstation: Bool
    @State private var flow = ComposeReviewFlow()
    @State private var reverting: UInt64?

    private var active: Bool {
        guard let model, model.studioStores.composeBuilder === store else { return false }
        let pro = model.studioStores.proWorkstation.state
        if workstation { return pro.canAccessWorkstation && pro.selectedSection == .rawCompose && store.state.canEditRawYAML }
        return store.state.selectedTab == .composeBuilder && store.state.canAccessStudio
    }

    private var current: ComposeReviewTarget? {
        guard active, let model, !model.checkingStudioAccess, case .ready = model.engine.phase else { return nil }
        return ComposeReviewTarget(
            state: store.state, session: model.studioStores.localStudio.state.scope, epoch: model.engine.epoch
        )
    }

    var body: some View {
        let state = store.state
        let target = current
        let job = flow.pending(for: target)
        VStack(alignment: .leading, spacing: 10) {
            Text("studio.compose.yaml_title").font(.headline)
            Text(LocalizedStringKey(state.canEditRawYAML ? "compose.live.intro" : "compose.review.limits"))
                .font(.callout).foregroundStyle(.secondary)
            if state.isEditingYAML && state.canEditRawYAML {
                ComposeSourceEditor(store: store, target: target, active: active, locked: job?.mutation != nil)
                    .disabled(job?.mutation != nil)
                ComposeDraftHint(source: state.reviewSource)
            } else {
                sourcePreview(state.compiledYAML)
            }
            controls(state, target: target, busy: job != nil)
            interruption(target)
            if let target, state.canEditRawYAML {
                Button("compose.live.discover", systemImage: "clock.arrow.circlepath") {
                    guard current == target else { return }
                    flow.discover(target)
                }
                .disabled(job != nil)
            }
            if target == nil {
                if model?.checkingStudioAccess == true { ProgressView("Loading…") }
                else { Text("compose.review.access").font(.callout) }
            }
            if let (ticket, result) = flow.visible(for: target) {
                review(result, ticket: ticket, state: state)
            }
        }
        .task(id: job) {
            guard let job, let model, !Task.isCancelled, flow.take(job, current: current) else { return }
            let response = await model.supervisor.reviewCompose(store.state, for: job)
            guard job == flow.pending(for: job.target) else { return }
            guard !Task.isCancelled, current == job.target else { return invalidate() }
            if let action = flow.finish(response, for: job, current: current, state: store.state) {
                store.send(action)
            } else if case .failure(.uncertain)? = flow.visible(for: current)?.1 {
                invalidate()
            }
        }
        .onChange(of: target) { invalidate() }
        .onChange(of: state.mutationGeneration) { reverting = nil }
        .onDisappear { invalidate() }
    }

    private func sourcePreview(_ yaml: String) -> some View {
        ScrollView {
            if yaml.isEmpty { Text("studio.error.graph_invalid") }
            else {
                Text(verbatim: yaml)
                    .font(.callout.monospaced()).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
            }
        }
        .frame(minHeight: 130, maxHeight: 190)
        .background(Color(nsColor: .textBackgroundColor), in: .rect(cornerRadius: 10))
        .accessibilityLabel(Text("studio.compose.yaml_title"))
    }

    private func controls(_ state: ComposeBlockBuilderState, target: ComposeReviewTarget?, busy: Bool) -> some View {
        HStack(spacing: 10) {
            if busy {
                let mutation = flow.pending(for: target)?.mutation != nil
                ProgressView().controlSize(.small)
                    .accessibilityLabel(Text("compose.review.checking"))
                    .accessibilityHidden(mutation)
                Button(LocalizedStringKey(mutation ? "compose.live.stop" : "compose.review.stop")) {
                    guard current == target else { return }
                    invalidate()
                }
            } else {
                Button("compose.review.check") {
                    guard let target, current == target else { return }
                    flow.begin(target)
                }
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(target == nil || state.reviewSource.isEmpty)
            }
            if flow.pending(for: target)?.mutation != nil {
                Text("compose.live.sending").font(.callout)
            } else if state.isEditingYAML {
                Button("Cancel") {
                    guard active, store.state.isEditingYAML, store.state.mutationGeneration == state.mutationGeneration else { return }
                    flow.begin(nil)
                    store.send(.leaveYAML)
                }
                .disabled(!active)
                .accessibilityHint(Text("compose.review.keepDraft"))
                revertButton(state)
            } else if state.canEditRawYAML {
                let resume = state.yamlDraft.map { !$0.utf8.elementsEqual(state.compiledYAML.utf8) } ?? false
                Button(LocalizedStringKey(resume ? "compose.review.resume" : "compose.review.edit")) {
                    guard active, store.state.canEditRawYAML, !store.state.isEditingYAML,
                          store.state.mutationGeneration == state.mutationGeneration else { return }
                    store.send(.editYAML(state.yamlDraft ?? state.compiledYAML))
                }
                .disabled(!active)
            }
        }
    }

    private func invalidate() {
        reverting = nil
        let interrupted = flow.detach()
        model?.studioStores.composeNotice.interrupt(interrupted)
    }

    private func revertButton(_ state: ComposeBlockBuilderState) -> some View {
        Button("Revert") {
            guard active, store.state.isEditingYAML, store.state.mutationGeneration == state.mutationGeneration else { return }
            reverting = state.mutationGeneration
        }
            .disabled(!active || state.compiledYAML.isEmpty || state.reviewSource.utf8.elementsEqual(state.compiledYAML.utf8))
            .confirmationDialog("compose.review.revertPrompt", isPresented: Binding(
                get: { active && store.state.isEditingYAML && reverting == store.state.mutationGeneration },
                set: { if !$0 { reverting = nil } }
            )) {
                Button("Revert", role: .destructive) {
                    defer { reverting = nil }
                    guard active, store.state.isEditingYAML, reverting == store.state.mutationGeneration else { return }
                    store.send(.editYAML(store.state.compiledYAML))
                }
                Button("Cancel", role: .cancel) {}
            }
    }

    @ViewBuilder private func review(
        _ result: ComposeReviewReply, ticket: ComposeReviewFlow.Ticket, state: ComposeBlockBuilderState
    ) -> some View {
        switch result {
        case .failure(let failure):
            ComposeReviewError(failure: failure)
        case .checked(let warnings, let source):
            Label("compose.review.valid", systemImage: "checkmark.circle")
            if warnings > 0 { LabeledContent("compose.review.warnings") { Text(verbatim: String(warnings)) } }
            Button("compose.review.preview") { flow.preview(ticket, current: current) }
                .accessibilityHint(Text("compose.review.previewNote"))
            Text("compose.review.previewNote").font(.callout)
            if workstation { ComposeReviewMirror(source: source) }
        case .live(let preview):
            live(preview, ticket: ticket, state: state)
        case .preview(let document, let delta):
            ComposeReplacementPreview(delta: delta, hasOriginal: !state.compiledYAML.isEmpty) {
                flow.confirm(ticket, current: current)
            }
            if workstation { ComposeReviewMirror(source: document.yaml) }
        }
    }
}

private extension ComposeYAMLPanel {
    @ViewBuilder func interruption(_ target: ComposeReviewTarget?) -> some View {
        if let notice = model?.studioStores.composeNotice, notice.visible(for: target) {
            ComposeReviewError(failure: .uncertain)
            Button("compose.live.dismiss") {
                if current == target { notice.acknowledge(target) }
            }
        }
    }

    @ViewBuilder func live(
        _ preview: ComposeBlockAPI.Preview, ticket: ComposeReviewFlow.Ticket, state: ComposeBlockBuilderState
    ) -> some View {
        if let operation = ticket.mutation {
            if operation == .apply {
                Label("compose.live.applied", systemImage: "checkmark.circle")
                if workstation {
                    SimpleComposeControl(model: model, state: state, name: state.pipelineName, title: state.pipelineName)
                }
            } else {
                Label("compose.live.restored", systemImage: "checkmark.circle")
            }
        } else if ticket.discovering && preview.status == .unchanged && preview.canRollback == false {
            Text("compose.live.noRestore")
        } else {
            ComposePreviewOutcome(preview: preview)
            if state.canEditRawYAML, let operation = preview.operation {
                ComposeLiveAction(operation: operation) {
                    guard store.state.canEditRawYAML else { return }
                    flow.execute(operation, offered: ticket, current: current)
                }
                .id(ticket.displayID)
            }
            if workstation && !ticket.discovering { ComposeReviewMirror(source: state.compiledYAML) }
        }
    }
}

struct ComposePreviewOutcome: View {
    let preview: ComposeBlockAPI.Preview

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            switch preview.status {
            case .ready:
                if preview.operation == .rollback { Label("compose.live.previous", systemImage: "arrow.uturn.backward") }
                else { Label("compose.review.ready", systemImage: "list.bullet.clipboard") }
            case .unchanged: Label("compose.live.unchanged", systemImage: "equal.circle")
            case .restart: Label("compose.review.restart", systemImage: "arrow.clockwise.circle")
            case .refused: Label("compose.review.refused", systemImage: "exclamationmark.triangle")
            }
            Group {
                LabeledContent("compose.review.added") { Text(verbatim: String(preview.added)) }
                LabeledContent("compose.review.removed") { Text(verbatim: String(preview.removed)) }
                LabeledContent("compose.review.reloaded") { Text(verbatim: String(preview.reloaded)) }
                LabeledContent("compose.review.kept") { Text(verbatim: String(preview.kept)) }
                LabeledContent("compose.review.pipelines") { Text(verbatim: String(preview.pipelines)) }
                if preview.switchesChat { Text("compose.review.chat") }
            }
            .font(.callout.monospacedDigit())
        }
    }
}

struct ComposeReplacementPreview: View {
    let delta: ComposeYAMLDelta
    let hasOriginal: Bool
    let confirm: @MainActor () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if delta.changed {
                LabeledContent("compose.review.firstChange") { Text(verbatim: String(delta.firstLine)) }
                if !hasOriginal { Text("compose.review.noOriginal").font(.callout) }
                ScrollView([.horizontal, .vertical]) {
                    VStack(alignment: .leading, spacing: 4) {
                        if !delta.removed.isEmpty { Text(verbatim: delta.removed) }
                        if !delta.added.isEmpty { Text(verbatim: delta.added) }
                    }
                    .font(.callout.monospaced()).textSelection(.enabled).padding(8)
                }
                .frame(minHeight: 100, maxHeight: 210)
                .background(Color(nsColor: .textBackgroundColor), in: .rect(cornerRadius: 8))
                .accessibilityLabel(Text("Line diff summary"))
                Text("compose.review.confirmNote").font(.callout)
                Button("compose.review.replace", role: .destructive) { confirm() }
                    .accessibilityHint(Text("compose.review.confirmNote"))
            } else {
                Label("compose.review.unchanged", systemImage: "equal.circle")
            }
        }
    }
}

private struct ComposeReviewMirror: View {
    let source: String
    @State private var path = "compose.yaml"

    var body: some View {
        DisclosureGroup("CLI Mirror") {
            VStack(alignment: .leading, spacing: 8) {
                Text("compose.review.cli").font(.callout)
                TextField("Compose file path", text: $path).accessibilityLabel(Text("Compose file path"))
                if let command = ComposeReviewCLI.mirror(path: path, source: source) {
                    HStack(alignment: .top, spacing: 8) {
                        Text(verbatim: command).font(.callout.monospaced()).textSelection(.enabled)
                        Spacer()
                        Button("Copy", systemImage: "doc.on.doc") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(command, forType: .string)
                        }
                        .controlSize(.small)
                        .buttonStyle(WorkspaceActionStyle())
                    }
                }
                Text("MCP Mirror").font(.headline)
                Text("compose.review.mcp").font(.callout)
            }
        }
    }
}

private struct ComposeDraftHint: View {
    let source: String

    private var hint: (Int, LocalizedStringKey)? {
        guard source.utf8.count <= 8192, let first = RawComposeEditorState.diagnose(source).first else { return nil }
        switch first.code {
        case "tab_indent": return (first.line, "compose.review.tabs")
        case "unclosed_quote": return (first.line, "compose.review.quote")
        case "missing_colon": return (first.line, "compose.review.mapping")
        case "duplicate_top_key": return (first.line, "compose.review.duplicate")
        default: return nil
        }
    }

    var body: some View {
        if let (line, message) = hint {
            HStack {
                Text("compose.review.hint")
                Text(verbatim: String(line)).monospacedDigit()
                Text(message)
            }
            .font(.callout)
            .accessibilityElement(children: .combine)
        }
    }
}

struct ComposeReviewError: View {
    let failure: ComposeReviewFailure

    private var title: LocalizedStringKey {
        switch failure {
        case .access: "compose.review.access"
        case .unavailable: "compose.review.unavailable"
        case .uncertain: "compose.live.uncertain"
        case .incompatible: "compose.review.incompatible"
        case .ambiguous: "compose.review.ambiguous"
        case .changed: "compose.review.changed"
        case .refused: "compose.review.refused"
        case .notRunning: "compose.live.notRunning"
        case .degraded: "compose.live.degraded"
        case .source(.duplicateKey): "compose.review.duplicate"
        case .source(.invalid): "compose.review.invalid"
        case .source(.wouldChangeSource): "compose.review.loss"
        case .source(.tooLarge): "compose.review.large"
        case .source: "compose.review.unsupported"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Label(title, systemImage: "exclamationmark.triangle")
            if case .source(.invalid(let row, let column)) = failure {
                if let row { LabeledContent("compose.review.line") { Text(verbatim: String(row)) } }
                if let column { LabeledContent("compose.review.column") { Text(verbatim: String(column)) } }
            } else if case .source(.duplicateKey(let row)) = failure, let row {
                LabeledContent("compose.review.line") { Text(verbatim: String(row)) }
            }
        }
        .font(.callout)
    }
}
