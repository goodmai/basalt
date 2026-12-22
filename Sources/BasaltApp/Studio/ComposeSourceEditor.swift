import BasaltAppCore
import BasaltCore
import SwiftUI

struct ComposeSourceEditor: View {
    private struct Suggestion {
        let target: ComposeReviewTarget?
        let revision: UInt64
        let completion: ComposeBlockCompletion
    }

    let store: ComposeBlockBuilderStore
    let target: ComposeReviewTarget?
    let active: Bool
    let locked: Bool
    @State private var edits = ComposeEditSequence()
    @State private var selection: TextSelection?
    @State private var selectionRevision: UInt64?
    @State private var suggestion: Suggestion?
    @State private var showing = false
    @FocusState private var focused: Bool

    private var draft: String { store.state.yamlDraft ?? "" }

    private var input: Binding<String> {
        let revision = store.state.mutationGeneration
        return Binding(get: { draft }, set: { source in
            guard edits.accepts(revision, current: store.state.mutationGeneration), active, !locked,
                  store.state.canEditRawYAML, store.state.isEditingYAML else { return }
            if !draft.utf8.elementsEqual(source.utf8) {
                store.send(.editYAML(source))
                edits.record(revision, committed: store.state.mutationGeneration)
            }
        })
    }

    private var caret: Binding<TextSelection?> {
        let revision = store.state.mutationGeneration
        return Binding(get: {
            let current = store.state.mutationGeneration
            return selectionRevision == current && edits.accepts(revision, current: current) ? selection : nil
        }, set: { value in
            let current = store.state.mutationGeneration
            guard edits.accepts(revision, current: current), active, !locked else { return }
            selectionRevision = current
            selection = value
        })
    }

    private var query: ComposeBlockCompletion.Query? {
        guard active, !locked, store.state.isEditingYAML, store.state.canEditRawYAML,
              selectionRevision == store.state.mutationGeneration,
              case .selection(let range)? = selection?.indices, range.isEmpty,
              let cursor = String.Index(range.lowerBound, within: draft) else { return nil }
        return .init(yaml: draft, cursor: cursor.utf16Offset(in: draft))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            TextEditor(text: input, selection: caret)
                .focused($focused)
                .font(.body.monospaced())
                .autocorrectionDisabled()
                .frame(minHeight: 220)
                .padding(6)
                .background(Color(nsColor: .textBackgroundColor), in: .rect(cornerRadius: 8))
                .accessibilityLabel(Text("Compose YAML editor"))
                .accessibilityHint(Text("compose.review.editorHint"))
            HStack {
                Button("compose.live.suggestions", systemImage: "text.badge.plus") {
                    suggestion = query.flatMap { input in
                        ComposeBlockCompletion(input).map {
                            Suggestion(target: target, revision: store.state.mutationGeneration, completion: $0)
                        }
                    }
                    showing = true
                }
                .disabled(locked || !active || query == nil)
                Spacer()
            }
            if showing {
                ScrollView { choices.frame(maxWidth: .infinity, alignment: .leading) }
                    .frame(maxHeight: 180)
                    .onChange(of: target) { dismiss() }
                    .onChange(of: active) { dismiss() }
                    .onChange(of: locked) { dismiss() }
                    .onChange(of: selection) { dismiss() }
                    .onDisappear { dismiss() }
            }
        }
        .onExitCommand { if showing { dismiss() } }
        .onChange(of: store.state.mutationGeneration) { _, revision in
            if selectionRevision != revision {
                selection = nil
                selectionRevision = nil
            }
            dismiss()
        }
    }

    private var choices: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let suggestion {
                ForEach(suggestion.completion.candidates, id: \.self) { candidate in
                    Button { accept(candidate, from: suggestion) } label: {
                        Text(verbatim: candidate).font(.body.monospaced()).lineLimit(2).truncationMode(.head)
                    }
                    .help(Text(verbatim: candidate))
                    .accessibilityHint(Text("compose.live.insert"))
                }
            } else {
                Text("compose.live.noSuggestions").foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .frame(maxWidth: 360)
    }

    private func dismiss() {
        suggestion = nil
        showing = false
    }

    private func accept(_ item: String, from offer: Suggestion) {
        defer { dismiss() }
        guard active, !locked, target == offer.target, store.state.mutationGeneration == offer.revision,
              let query, let next = offer.completion.accepting(item, for: query) else { return }
        store.send(.editYAML(next))
        let offset = offer.completion.start + item.utf16.count
        if store.state.yamlDraft?.utf8.elementsEqual(next.utf8) == true,
           let point = ComposeBlockCompletion.index(offset, in: next) {
            caret.wrappedValue = TextSelection(insertionPoint: point)
            focused = true
        }
    }
}

struct ComposeLiveAction: View {
    let operation: ComposeBlockAPI.Operation
    let execute: () -> Void
    @State private var confirming = false

    private var label: LocalizedStringKey {
        operation == .apply ? "compose.live.apply" : "compose.live.rollback"
    }

    var body: some View {
        Button(label) { confirming = true }
            .confirmationDialog(label, isPresented: $confirming, titleVisibility: .visible) {
                Button(label, role: .destructive, action: execute)
                Button("Cancel", role: .cancel) {}
            } message: {
                if operation == .apply { Text("compose.live.confirmApply") }
                else { Text("compose.live.confirmRollback") }
            }
    }
}
