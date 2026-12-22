import BasaltAppCore
import BasaltCore
import Foundation
import SwiftUI

enum SimplePromotionSource {
    case studio
    case labs(LabsGraduationPayload)
    case compose(name: String, source: String)

    var title: LocalizedStringKey {
        switch self {
        case .studio: "simple.manage"
        case .labs: "labs.action.graduate"
        case .compose: "studio.compose.promote"
        }
    }

    var preset: SimplePromotionTarget? {
        switch self {
        case .studio: nil
        case .labs(let reward): .compose(name: reward.presetID, source: nil, requiredModelID: reward.modelID)
        case .compose(let name, let source): .compose(name: name, source: source)
        }
    }
}

struct SimplePromotionButton: View {
    let model: AppModel
    let source: SimplePromotionSource
    @State private var presentation: Int?

    var body: some View {
        let connection = model.simpleOpening.connection
        let showing = Binding(get: { presentation == connection }, set: { if !$0 { presentation = nil } })
        Button(source.title, systemImage: "checkmark.circle") { presentation = connection }
            .sheet(isPresented: showing) {
                SimplePromotionSheet(model: model, source: source, connection: connection)
            }
    }
}

struct SimplePromotionSheet: View {
    let model: AppModel
    let source: SimplePromotionSource
    let connection: Int
    @Environment(\.dismiss) private var dismiss
    @State private var flow = SimplePromotion()

    var body: some View {
        SimplePromotionPanel(source: source, flow: $flow)
            .task(id: flow.generation) { await perform() }
    }

    private func perform() async {
        guard case .working = flow.phase, connection == model.simpleOpening.connection else { return }
        let work = flow
        let expected = model.engine
        do {
            let client = try await model.supervisor.promotionClient(for: expected)
            guard model.engine == expected, connection == model.simpleOpening.connection,
                  !Task.isCancelled, work.generation == flow.generation else {
                throw SimpleSelectionProblem.changed
            }
            let result = try await work.execute(using: client)
            guard !Task.isCancelled, work.generation == flow.generation,
                  await model.supervisor.simpleClient?.scope == client.scope,
                  model.engine == expected else { throw SimpleSelectionProblem.changed }
            guard !Task.isCancelled, work.generation == flow.generation,
                  connection == model.simpleOpening.connection else { return }
            flow.receive(result, for: work.generation, scope: client.scope)
            complete()
        } catch {
            guard !Task.isCancelled, connection == model.simpleOpening.connection else { return }
            flow.receive(.failed(SimpleSelectionProblem(error)), for: work.generation, scope: nil)
        }
    }

    private func complete() {
        if case .cancelled = flow.phase { dismiss() }
        guard case .saved(let result) = flow.phase, case .labs(let payload) = source,
              result.current?.kind == .compose, result.current?.id == payload.presetID else { return }
        let labs = model.studioStores.labs
        guard labs.state.isLabsEnabled, labs.state.engine.graduationPayload() == payload else { return }
        dismiss()
        labs.send(.graduationSucceeded(payload))
    }
}

struct SimplePromotionPanel: View {
    let source: SimplePromotionSource
    @Binding var flow: SimplePromotion
    @Environment(\.dismiss) private var dismiss
    @State private var adapter = ""

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text(source.title).font(.title2.bold())
                Text("simple.scope").foregroundStyle(.secondary)
                content
            }
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(20)
        }
        .frame(minWidth: 350, idealWidth: 440, minHeight: 380, idealHeight: 520)
        .interactiveDismissDisabled()
    }

    @ViewBuilder private var content: some View {
        switch flow.phase {
        case .working(let command):
            ProgressView("simple.checking")
            if case .finish(_, confirm: true) = command {
                Text("simple.confirmInFlight").foregroundStyle(.secondary)
            }
            close
        case .ready(let state):
            SimpleSelectionSummary(title: "simple.current", selection: state.current)
            version(state.version)
            choices(state)
            close
        case .preview(let ticket):
            SimplePreviewContent(ticket: ticket)
            Button("simple.confirm") { flow.finish(confirm: true) }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.return, modifiers: .command)
            Button("Cancel") { flow.finish(confirm: false) }
                .keyboardShortcut(.cancelAction)
        case .saved(let state):
            SimpleSelectionSummary(title: "simple.saved", selection: state.current)
            version(state.version)
            close
        case .failed(let problem):
            SimpleProblemLabel(problem: problem)
            Button("Refresh") { flow.refresh() }
            close
        case .cancelled:
            close
        }
    }

    private var close: some View {
        Button("Close") {
            flow.stopWaiting()
            dismiss()
        }
        .keyboardShortcut(.cancelAction)
    }

    private func version(_ value: String) -> some View {
        LabeledContent("simple.version") { Text(verbatim: value).textSelection(.enabled) }
    }

    @ViewBuilder private func choices(_ state: SimpleSelectionState) -> some View {
        if let target = source.preset {
            Text("simple.activeOnly")
            if case .compose(let name, _, _) = target, let name { Text(verbatim: name).font(.headline) }
            Button("simple.previewPreset") { flow.preview(target) }
        } else {
            Button("simple.previewModel") { flow.preview(.model) }
            TextField("simple.adapterName", text: $adapter).textFieldStyle(.roundedBorder)
            Button("simple.previewAdapter") { flow.preview(.adapter(adapter)) }
                .disabled(!SimpleSelectionClient.validAdapter(adapter))
            Button("simple.previewPreset") { flow.preview(.compose(name: nil, source: nil)) }
            if state.canRollback {
                Divider()
                Button("simple.rollback") { flow.preview(nil) }
            }
        }
    }
}

struct SimplePreviewContent: View {
    let ticket: SimpleSelectionPreview

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            SimpleSelectionSummary(title: "simple.current", selection: ticket.current)
            Divider()
            SimpleSelectionSummary(title: ticket.rollback ? "simple.restore" : "simple.proposed", selection: ticket.proposed)
            LabeledContent("simple.version") { Text(verbatim: ticket.version) }
        }
    }
}

struct SimpleSelectionSummary: View {
    let title: LocalizedStringKey
    let selection: SimpleSelection?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.headline)
            if let selection {
                LabeledContent("Model") { Text(verbatim: selection.modelID) }
                    .accessibilityElement(children: .combine)
                switch selection.kind {
                case .model: Text("simple.base")
                case .adapter: LabeledContent("simple.adapterName") { Text(verbatim: selection.id) }
                case .compose: LabeledContent("simple.preset") { Text(verbatim: selection.id) }
                }
                LabeledContent("simple.revision") {
                    Text(verbatim: selection.revision).font(.callout.monospaced())
                }
                .accessibilityElement(children: .combine)
            } else {
                Text("simple.noSelection")
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
    }
}

struct SimpleProblemLabel: View {
    let problem: SimpleSelectionProblem

    var body: some View {
        Label(LocalizedStringKey(problem.messageKey), systemImage: "exclamationmark.triangle")
            .fixedSize(horizontal: false, vertical: true)
    }
}

struct SimpleChatFeedback: View {
    let model: AppModel

    var body: some View {
        if let draft = model.simpleOpening.draft {
            HStack {
                if let failure = model.simpleOpening.failure {
                    SimpleProblemLabel(problem: failure)
                    Button("Retry") { model.openChat(draft, mode: .simple) }
                } else {
                    ProgressView("simple.checking")
                }
                Button("Cancel") { model.simpleOpening.clear() }
            }
            .padding(8)
        } else if let id = model.selection, model.simpleOpening.unconnected == id {
            Label("simple.connect", systemImage: "link").padding(8)
        } else if let id = model.selection, let route = model.chats[id]?.state.conversation.simpleRoute {
            DisclosureGroup("simple.pinned") {
                SimpleSelectionSummary(title: "simple.current", selection: route.selection)
                LabeledContent("simple.version") { Text(verbatim: route.version) }
            }
            .padding(8)
        }
    }
}

struct SimpleComposeControl: View {
    let model: AppModel?
    let state: ComposeBlockBuilderState
    let name: String
    let title: String

    var body: some View {
        if let model, let candidate {
            SimplePromotionButton(model: model, source: candidate)
                .buttonStyle(WorkspaceActionStyle(prominent: true))
                .id(state.mutationGeneration)
        } else {
            Text("simple.presetInvalid").foregroundStyle(.secondary)
        }
    }

    var candidate: SimplePromotionSource? {
        let id = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty, !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              state.canAccessStudio, !state.isEditingYAML, state.validationReport.isValid, state.distillationError == nil,
              state.compileError == nil, !state.compiledYAML.isEmpty,
              !state.validationReport.warnings.contains(.missingOutputNode),
              let model = state.graph.nodes.first(where: { $0.kind == .model }) else { return nil }
        let source = model.modelOrRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !source.isEmpty else { return nil }
        return .compose(name: id, source: source)
    }
}
