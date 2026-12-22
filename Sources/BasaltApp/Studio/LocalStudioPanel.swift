import BasaltAppCore
import BasaltCore
import SwiftUI

struct LocalStudioPanel: View {
    let store: LocalStudioStore
    @State private var intent: Intent?

    init(store: LocalStudioStore) {
        self.store = store
    }

    private enum Intent {
        case start(UInt64)
        case retry(UInt64)
        case stop(UInt64)

        var title: LocalizedStringKey {
            switch self {
            case .start: "studio.local.confirmStart"
            case .retry: "studio.local.confirmRetry"
            case .stop: "studio.local.confirmStop"
            }
        }
    }

    var body: some View {
        let state = store.state
        VStack(alignment: .leading, spacing: 12) {
            Label("studio.local.title", systemImage: "cpu")
                .font(.title2.bold())
                .accessibilityAddTraits(.isHeader)
            if let issue = state.problem {
                Label(LocalizedStringKey("studio.local.error." + issue.rawValue), systemImage: "exclamationmark.triangle")
            }
            if state.scope == nil {
                Text("studio.local.connect")
            } else {
                if state.stage.canEdit { editor }
                if let inspection = state.stage.inspection { review(inspection) }
                if let job = state.stage.snapshot { progress(job) }
                actions(state)
                if state.stage.canStop {
                    Button("studio.finetune.action.cancel", role: .destructive) { intent = .stop(state.generation) }
                        .buttonStyle(WorkspaceActionStyle())
                        .keyboardShortcut(".", modifiers: .command)
                }
            }
        }
        .font(.callout)
        .monospacedDigit()
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
        .onChange(of: state.generation) { _, _ in intent = nil }
        .confirmationDialog(
            intent?.title ?? "studio.local.confirmStart",
            isPresented: Binding(get: { intent != nil }, set: { if !$0 { intent = nil } }),
            titleVisibility: .visible
        ) {
            confirmation
            Button("Cancel", role: .cancel) {}
        }
    }

    @ViewBuilder private var confirmation: some View {
        switch intent {
        case .start(let generation):
            Button("studio.finetune.action.start") { store.send(.intent(.start(generation: generation, id: UUID()))) }
        case .retry(let generation):
            Button("studio.local.retry") { store.send(.intent(.retry(generation: generation))) }
        case .stop(let generation):
            Button("studio.finetune.action.cancel", role: .destructive) { store.send(.intent(.stop(generation: generation))) }
        case nil: EmptyView()
        }
    }

    private var editor: some View {
        let draft = Binding(get: { store.state.draft }, set: { store.send(.edit($0)) })
        let value = store.state.draft
        return VStack(alignment: .leading, spacing: 8) {
            Text("studio.local.help").foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            TextField("studio.local.file", text: draft.filename)
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel("studio.local.file")
            Toggle("studio.local.includeLean", isOn: draft.includeLean)
            if value.includeLean {
                TextField("studio.local.leanFile", text: draft.leanFilename)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel("studio.local.leanFile")
                Stepper(value: draft.leanPercent, in: 1...99) {
                    LabeledContent("studio.local.leanWeight", value: "\(value.leanPercent)%")
                }
            }
            Stepper(value: draft.steps, in: 1...10_000) {
                LabeledContent("studio.finetune.hp.steps", value: "\(value.steps)")
            }
        }
    }

    @ViewBuilder private func actions(_ state: LocalStudioState) -> some View {
        let generation = state.generation
        switch state.stage {
        case .editing:
            let invalid = state.draft.recipe(modelID: state.modelID) == nil
            if invalid { Text("studio.local.badFilename") }
            Button("studio.local.inspect") { store.send(.intent(.inspect)) }
                .disabled(invalid)
                .buttonStyle(WorkspaceActionStyle(prominent: true))
        case .inspecting: ProgressView("studio.local.inspecting")
        case .review:
            Button("studio.local.validate") { store.send(.intent(.validate)) }
                .buttonStyle(WorkspaceActionStyle(prominent: true))
        case .validating: ProgressView("studio.local.validating")
        case .ready(let inspection):
            Button("studio.finetune.action.start") { intent = .start(generation) }
                .disabled(!inspection.hasTrainingSplit)
                .buttonStyle(WorkspaceActionStyle(prominent: true))
                .keyboardShortcut(.return, modifiers: .command)
        case .submitting: ProgressView("studio.local.starting")
        case .uncertain:
            Text("studio.local.uncertain")
            Button("studio.local.retry") { intent = .retry(generation) }
                .buttonStyle(WorkspaceActionStyle())
        case .exhausted, .tracking: EmptyView()
        case .recovering: ProgressView("studio.local.recovering")
        case .offline:
            Button("studio.local.reconnect") { store.send(.intent(.reconnect)) }
                .buttonStyle(WorkspaceActionStyle())
        case .stopping: ProgressView("studio.local.stopping")
        case .finished:
            Button("studio.local.reset") { store.send(.reset) }
                .buttonStyle(WorkspaceActionStyle())
        }
    }
}

extension LocalStudioPanel {
    private func review(_ value: StudioInspection) -> some View {
        let recipe = value.recipe
        let hp = recipe.hyperparameters
        return VStack(alignment: .leading, spacing: 8) {
            Divider()
            Text("studio.local.review").font(.headline).accessibilityAddTraits(.isHeader)
            if !value.hasTrainingSplit {
                Label("studio.local.splitRequired", systemImage: "exclamationmark.triangle")
                    .fixedSize(horizontal: false, vertical: true)
            }
            metric("Model", recipe.modelID)
            ForEach(recipe.corpus.entries) { entry in
                metric(LocalizedStringKey(entry.kind.titleKey), "\(entry.locator) · \(entry.weight.formatted(.percent.precision(.fractionLength(0...2))))")
            }
            Text("studio.local.deduplicated")
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 165), alignment: .leading)], alignment: .leading, spacing: 8) {
                metric("studio.finetune.hp.steps", "\(hp.steps)")
                metric("studio.finetune.hp.rank", "\(hp.rank)")
                metric("studio.finetune.hp.alpha", "\(hp.alpha)")
                metric("studio.finetune.hp.lr", "\(hp.learningRate)")
                metric("studio.finetune.hp.batch", "\(hp.batchSize) × \(hp.gradAccum)")
                metric("studio.local.length", "\(hp.sequenceLength)")
                metric("studio.finetune.hp.evalEvery", "\(hp.evalEvery)")
                metric("studio.local.accepted", "\(value.accepted)")
                metric("studio.local.malformed", "\(value.malformed)")
                metric("studio.local.duplicates", "\(value.duplicates)")
                metric("studio.local.filtered", "\(value.filtered)")
                metric("studio.local.trainCount", "\(value.trainCount)")
                metric("studio.local.validationCount", "\(value.validationCount)")
            }
            metric("studio.local.histogram", value.histogram.map { String($0) }.joined(separator: " · "))
            metric("studio.local.tokenizer", value.tokenizerRevision)
        }
    }

    private func metric(_ key: LocalizedStringKey, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(key).foregroundStyle(.secondary)
            Text(verbatim: value).fontWeight(.medium).textSelection(.enabled)
        }
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .combine)
    }

    private func progress(_ job: StudioJobSnapshot) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(LocalizedStringKey("studio.local.phase." + job.phase.rawValue))
                .font(.headline)
                .accessibilityAddTraits(.isHeader)
            ProgressView(value: Double(job.step), total: Double(job.totalSteps))
                .accessibilityLabel("studio.finetune.hp.steps")
                .accessibilityValue(Text(verbatim: "\(job.step) / \(job.totalSteps)"))
            LabeledContent("studio.finetune.hp.steps", value: "\(job.step) / \(job.totalSteps)")
            if let loss = job.loss { LabeledContent("studio.local.loss", value: "\(loss)") }
            LabeledContent("studio.local.elapsed", value: job.elapsedSeconds.formatted(.number.precision(.fractionLength(1))))
            metric("studio.local.job", job.jobID)
            if let artifact = job.artifactID { metric("studio.local.artifact", artifact) }
            if let failure = job.failure, job.phase == .failed {
                Text(LocalizedStringKey("studio.local.failure." + failure.rawValue))
            }
        }
    }
}
