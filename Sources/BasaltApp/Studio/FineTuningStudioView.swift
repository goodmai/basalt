import BasaltAppCore
import BasaltCore
import SwiftUI

public typealias FineTuningStudioStore = Store<FineTuningStudioState, FineTuningStudioAction, FineTuningStudioEffect>

public struct FineTuningStudioView: View {
    let store: FineTuningStudioStore
    private let model: AppModel?

    public init(store: FineTuningStudioStore) {
        self.store = store
        self.model = nil
    }

    public init(model: AppModel) {
        self.store = model.studioStores.fineTuning
        self.model = model
    }

    public var body: some View {
        let state = store.state
        Group {
            if state.canAccessStudio {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        if let model {
                            LocalStudioPanel(store: model.studioStores.localStudio)
                                .onChange(of: model.model, initial: true) { _, id in
                                    model.studioStores.localStudio.send(.model(id))
                                }
                            DisclosureGroup("studio.local.preview") {
                                ScrollView(.horizontal) { preview(state).frame(minWidth: 620) }
                            }
                        } else {
                            preview(state)
                        }
                    }
                    .padding(18)
                }
            } else {
                modeLockedCard
                    .padding(24)
            }
        }
        .frame(minWidth: model == nil ? 560 : 400, minHeight: 520)
    }

    private func preview(_ state: FineTuningStudioState) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            headerCard(state)
            if model == nil && !state.remoteSubmissionAvailable {
                Label("studio.finetune.previewNotice", systemImage: "info.circle")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.secondary.opacity(0.10), in: .rect(cornerRadius: 10))
            }
            if let error = state.validationError {
                validationBanner(errorKey: error.errorKey, detail: error.errorDescription)
            } else if let serverErrorKey = state.serverErrorKey {
                validationBanner(errorKey: serverErrorKey, detail: state.serverError)
            } else if let serverError = state.serverError {
                validationBanner(errorKey: "studio.finetune.error.server", detail: serverError)
            }
            methodAndPresetCard(state)
            corpusMixerCard(state)
            if model == nil { footerBar(state) }
        }
    }

    private var modeLockedCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(LocalizedStringKey("studio.finetune.modeLocked.title"), systemImage: "lock.shield")
                .font(.title3.weight(.semibold))
                .foregroundStyle(.primary)
            Text(LocalizedStringKey("studio.finetune.modeLocked.body"))
                .font(.callout)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(18)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
        .accessibilityElement(children: .combine)
    }

    private func validationBanner(errorKey: String, detail: String?) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(LocalizedStringKey(errorKey))
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(.primary)
                if let detail {
                    Text(verbatim: detail)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
        }
        .padding(12)
        .background(Color.red.opacity(0.12), in: .rect(cornerRadius: 12))
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(Color.red.opacity(0.45), lineWidth: 1)
        }
        .accessibilityElement(children: .combine)
    }
}

extension FineTuningStudioView {
    private func headerCard(_ state: FineTuningStudioState) -> some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(LocalizedStringKey("studio.finetune.title"))
                    .font(.title2.bold())
                    .foregroundStyle(.primary)
                Text(LocalizedStringKey("studio.finetune.subtitle"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                Text(verbatim: state.modelId)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer()
            umaFitBadge(state.estimate)
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    private func fitPresentation(_ tier: FineTuningFitTier?) -> (Color, String, String) {
        switch tier {
        case .comfortable: (.green, "checkmark.circle.fill", "studio.finetune.fit.comfortable")
        case .tight: (.orange, "exclamationmark.circle.fill", "studio.finetune.fit.tight")
        case .exceedsUMA: (.red, "xmark.octagon.fill", "studio.finetune.fit.exceedsUMA")
        case nil: (.secondary, "questionmark.circle", "studio.finetune.fit.unavailable")
        }
    }

    private func umaFitBadge(_ estimate: FineTuningEstimate?) -> some View {
        let (tint, symbol, labelKey) = fitPresentation(estimate?.fitTier)
        return VStack(alignment: .trailing, spacing: 4) {
            Label(LocalizedStringKey(labelKey), systemImage: symbol)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.primary)
            if let estimate {
                Text(verbatim: "\(estimate.formattedTotalGiB) / \(estimate.formattedUsableGiB)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(tint.opacity(0.14), in: .rect(cornerRadius: 12))
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(tint.opacity(0.45), lineWidth: 1)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(LocalizedStringKey("studio.finetune.accessibility.umaFit"))
    }

    private func methodAndPresetCard(_ state: FineTuningStudioState) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(LocalizedStringKey("studio.finetune.section.method"))
                .font(.headline)
            HStack(spacing: 12) {
                Picker(
                    selection: Binding(
                        get: { state.method },
                        set: { store.send(.selectMethod($0)) }
                    )
                ) {
                    ForEach(FineTuningMethod.allCases) { method in
                        Text(LocalizedStringKey(method.titleKey)).tag(method)
                    }
                } label: {
                    Text(LocalizedStringKey("studio.finetune.method.label"))
                }
                .workspaceMenu("studio.finetune.method.label", value: Text(LocalizedStringKey(state.method.titleKey)))
                Picker(
                    selection: Binding(
                        get: { state.preset },
                        set: { store.send(.selectPreset($0)) }
                    )
                ) {
                    ForEach(StudioPreset.allCases) { preset in
                        Text(LocalizedStringKey(preset.titleKey)).tag(preset)
                    }
                } label: {
                    Text(LocalizedStringKey("studio.finetune.preset.label"))
                }
                .pickerStyle(.segmented)
                .accessibilityLabel(LocalizedStringKey("studio.finetune.preset.label"))
            }
            hyperparameterSummary(state.hyperparameters, usesAdapter: state.method.usesAdapter)
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    private func hyperparameterSummary(_ hp: StudioHyperparameters, usesAdapter: Bool) -> some View {
        HStack(spacing: 14) {
            metricCell("studio.finetune.hp.lr", value: String(format: "%.1e", hp.learningRate))
            if usesAdapter {
                metricCell("studio.finetune.hp.rank", value: "\(hp.rank)")
                metricCell("studio.finetune.hp.alpha", value: "\(hp.alpha)")
            }
            metricCell("studio.finetune.hp.steps", value: "\(hp.steps)")
            metricCell("studio.finetune.hp.batch", value: "\(hp.batchSize)×\(hp.gradAccum)")
            metricCell("studio.finetune.hp.evalEvery", value: "\(hp.evalEvery)")
            Spacer()
        }
    }

    private func metricCell(_ titleKey: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(LocalizedStringKey(titleKey))
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(verbatim: value)
                .font(.caption.monospacedDigit().weight(.semibold))
                .foregroundStyle(.primary)
        }
        .accessibilityElement(children: .combine)
    }
}

extension FineTuningStudioView {
    private func corpusMixerCard(_ state: FineTuningStudioState) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(LocalizedStringKey("studio.finetune.section.corpus"))
                    .font(.headline)
                Spacer()
                Button(LocalizedStringKey("studio.finetune.corpus.normalize")) {
                    store.send(.normalizeCorpus)
                }
                .buttonStyle(WorkspaceActionStyle())
                addSourceMenu
            }
            HStack(spacing: 16) {
                Toggle(
                    LocalizedStringKey("studio.finetune.corpus.deduplicate"),
                    isOn: Binding(
                        get: { state.corpus.deduplicate },
                        set: { store.send(.setDeduplicate($0)) }
                    )
                )
                .toggleStyle(.switch)
                Toggle(
                    LocalizedStringKey("studio.finetune.corpus.leanToggle"),
                    isOn: Binding(
                        get: { state.corpus.containsLeanMathRepo },
                        set: { store.send(.setLeanMathRepoEnabled($0)) }
                    )
                )
                .toggleStyle(.switch)
                Spacer()
            }
            ForEach(state.corpus.entries) { entry in
                corpusRow(entry, normalizedWeight: normalizedFraction(for: entry.id, in: state))
            }
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    private var addSourceMenu: some View {
        Menu {
            ForEach(CorpusSourceKind.allCases) { kind in
                Button(LocalizedStringKey(kind.titleKey)) {
                    let nextID = store.state.nextCorpusID(for: kind)
                    store.send(
                        .addCorpusEntry(
                            CorpusSourceEntry(id: nextID, kind: kind, locator: kind.defaultLocator, weight: 0.15)
                        )
                    )
                }
            }
        } label: {
            Label(LocalizedStringKey("studio.finetune.corpus.add"), systemImage: "plus.circle")
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
        .accessibilityLabel(LocalizedStringKey("studio.finetune.corpus.add"))
    }

    private func corpusRow(_ entry: CorpusSourceEntry, normalizedWeight: Double?) -> some View {
        HStack(spacing: 10) {
            Text(LocalizedStringKey(entry.kind.titleKey))
                .font(.caption.weight(.semibold))
                .frame(width: 112, alignment: .leading)
            TextField(
                LocalizedStringKey("studio.finetune.corpus.locatorPlaceholder"),
                text: Binding(
                    get: { entry.locator },
                    set: { store.send(.setCorpusLocator(id: entry.id, locator: $0)) }
                )
            )
            .textFieldStyle(.roundedBorder)
            .frame(minWidth: 140)
            .accessibilityLabel(LocalizedStringKey(entry.kind.titleKey))
            Slider(
                value: Binding(
                    get: { max(0.0, min(1.0, entry.weight.isFinite ? entry.weight : 0.0)) },
                    set: { store.send(.setCorpusWeight(id: entry.id, weight: $0)) }
                ),
                in: 0...1
            )
            .frame(width: 110)
            .accessibilityLabel(LocalizedStringKey("studio.finetune.accessibility.corpusWeight"))
            .accessibilityValue(normalizedPercentText(normalizedWeight))
            Text(verbatim: normalizedPercentText(normalizedWeight))
                .font(.caption.monospacedDigit())
                .frame(width: 48, alignment: .trailing)
            Button {
                store.send(.removeCorpusEntry(id: entry.id))
            } label: {
                Image(systemName: "trash")
            }
            .buttonStyle(.borderless)
            .accessibilityLabel(LocalizedStringKey("studio.finetune.corpus.remove"))
        }
    }

    private func footerBar(_ state: FineTuningStudioState) -> some View {
        HStack(spacing: 12) {
            if let estimate = state.estimate {
                Label {
                    Text(verbatim: estimate.formattedETA)
                } icon: {
                    Image(systemName: "clock")
                }
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .accessibilityLabel(LocalizedStringKey("studio.finetune.accessibility.eta"))
                    .accessibilityValue(estimate.formattedETA)
            }
            Spacer()
            if state.activeJobID != nil || state.isSubmitting {
                Button(LocalizedStringKey("studio.finetune.action.cancel")) {
                    store.send(.cancelActiveJob)
                }
                .buttonStyle(WorkspaceActionStyle())
            }
            Button(LocalizedStringKey("studio.finetune.action.start")) {
                store.send(.validateAndSubmit)
            }
            .disabled(!state.canSubmit)
            .buttonStyle(WorkspaceActionStyle(prominent: true))
            .accessibilityHint(LocalizedStringKey("studio.finetune.accessibility.startHint"))
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
    }

    private func normalizedFraction(for id: String, in state: FineTuningStudioState) -> Double? {
        state.normalizedCorpus?.entries.first { $0.id == id }?.weight
    }

    private func normalizedPercentText(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "—" }
        return String(format: "%.0f%%", value * 100.0)
    }
}
