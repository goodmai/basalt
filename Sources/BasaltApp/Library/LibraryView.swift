import BasaltAppCore
import SwiftUI

public struct LibraryView: View {
    let store: LibraryStore
    @State private var containerRef = ""
    @State private var deleting: String?
    @Environment(\.glassSurfacePolicy) private var policy

    public init(store: LibraryStore) { self.store = store }

    public var body: some View {
        List {
            if store.state.containers.selectedTab == .containers {
                ContainersSectionList(store: store)
            } else {
                modelSections
            }
        }
        .scrollEdgeEffectStyle(policy.usesLiquidGlass ? .automatic : .hard, for: .top)
        .safeAreaBar(edge: .top) {
            topBar
        }
        .frame(minWidth: 560, minHeight: 360)
        .sheet(
            isPresented: Binding(
                get: { store.state.convertDraft != nil },
                set: { if !$0 { store.send(.closeConvert) } })
        ) {
            ConvertModelSheet(store: store)
        }
        .sheet(
            isPresented: Binding(
                get: { store.state.publishDraft != nil },
                set: { if !$0 { store.send(.closePublish) } })
        ) {
            PublishModelSheet(store: store)
        }
        .confirmationDialog(
            "Delete \(deleting ?? "")?",
            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } })
        ) {
            Button("Delete", role: .destructive) { deleting.map { store.send(.delete($0)) } }
        } message: {
            Text("Its files are removed from the Hugging Face cache. It can be downloaded again.")
        }
        .task { store.send(.appeared) }
    }

    @ViewBuilder
    private var modelSections: some View {
        if !store.state.publishes.isEmpty {
            Section("Publishing") {
                ForEach(store.state.publishes.keys.sorted(), id: \.self) { id in
                    if let job = store.state.publishes[id] {
                        PublishRow(job: job, store: store)
                    }
                }
            }
        }
        if !store.state.conversions.isEmpty {
            Section("Converting") {
                ForEach(store.state.conversions.keys.sorted(), id: \.self) { id in
                    if let job = store.state.conversions[id] {
                        ConversionRow(job: job, store: store)
                    }
                }
            }
        }
        if !store.state.downloads.isEmpty {
            Section("Downloading") {
                ForEach(store.state.downloads.keys.sorted(), id: \.self) { id in
                    DownloadRow(id: id, download: store.state.downloads[id] ?? Download(), store: store)
                }
            }
        }
        Section {
            let models = store.state.visibleModels
            if store.state.localFilter.validationError != nil {
                Text("Check your filters to see matching models.").foregroundStyle(.secondary)
            } else if store.state.localFilter.requestFailed {
                Text("Couldn’t refresh local matches. Showing cached results.").foregroundStyle(.secondary)
            }
            if models.isEmpty && store.state.localFilter.query.hasAnyCriteria && !store.state.localFilter.isSearching {
                Text("No local models match these filters.").foregroundStyle(.secondary)
            }
            ForEach(models) { model in
                ModelRow(model: model, fit: store.state.fits[model.id], store: store) { deleting = model.id }
            }
        } header: {
            HStack {
                Text("On this Mac")
                Spacer()
                LibraryFilterButton(store: store, scope: .local)
            }
        }
    }

    private var topBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker(
                "Library Mode",
                selection: Binding(
                    get: { store.state.containers.selectedTab },
                    set: { store.send(.selectTab($0)) }
                )
            ) {
                Text("Models").tag(ContainerLibraryState.Tab.models)
                Text("Containers").tag(ContainerLibraryState.Tab.containers)
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .padding(.horizontal, 12)
            .padding(.top, 8)

            if store.state.containers.selectedTab == .containers {
                ContainerPullBar(store: store, refInput: $containerRef)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 6)
            } else {
                downloadBar
            }
        }
    }

    private var downloadBar: some View {
        GlassEffectContainer(spacing: 8) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Image(systemName: "arrow.down.circle")
                        .foregroundStyle(.secondary)
                    TextField("Search Hugging Face or paste org/repo", text: Binding(
                        get: { store.state.searchQuery },
                        set: { store.send(.searchQueryChanged($0)) }
                    ))
                        .textFieldStyle(.plain)
                        .onSubmit(download)
                        .help("Search Hugging Face or paste org/repo (e.g. mlx-community/Qwen3-4B-4bit)")
                    LibraryFilterButton(store: store, scope: .hub)
                    Button("Download", action: download)
                        .controlSize(.small)
                        .adaptiveGlassButton(prominent: true)
                        .disabled(!LibraryReducer.isRepoID(repo))
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .adaptiveGlass(.chromeRegular, in: .capsule)

                if store.state.hubFilter.validationError != nil {
                    Text("Check your filters to see matching models.").foregroundStyle(.secondary)
                } else if store.state.hubFilter.requestFailed {
                    Text("Couldn’t search the Hub.").foregroundStyle(.secondary)
                } else if store.state.hubFilter.hasNoMatches {
                    Text("No Hub models match these filters.").foregroundStyle(.secondary)
                } else if !store.state.hubSuggestions.isEmpty {
                    HubSuggestionList(suggestions: store.state.hubSuggestions) { chosen in
                        store.send(.download(chosen))
                    }
                }

                if let problem = store.state.problem {
                    Label(problem, systemImage: "exclamationmark.triangle")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 8)
                }
            }
            .padding(.horizontal, 12)
            .padding(.top, 10)
            .padding(.bottom, 6)
        }
    }

    private var repo: String { store.state.searchQuery.trimmingCharacters(in: .whitespacesAndNewlines) }

    func download() {
        guard LibraryReducer.isRepoID(repo) else { return }
        store.send(.download(repo))
    }
}

struct HubSuggestionList: View {
    let suggestions: [HubModelSuggestion]
    let pick: (String) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(suggestions.prefix(6)) { item in
                HStack(spacing: 8) {
                    Text(item.id)
                        .font(.callout)
                        .lineLimit(1)
                    if item.quantization != "unknown" {
                        Text(item.quantization)
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background(Color.accentColor.opacity(0.14), in: .capsule)
                    }
                    Spacer()
                    Text("\(item.downloads)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                    Button("Download") { pick(item.id) }
                        .controlSize(.mini)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
            }
        }
        .padding(.vertical, 4)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
    }
}

struct ModelRow: View {
    let model: LibraryModel
    let fit: ModelFit?
    let store: LibraryStore
    let delete: () -> Void

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(model.id).lineLimit(1)
                Text(ByteCountFormatter.string(fromByteCount: model.sizeBytes, countStyle: .file))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            FitBadge(fit: fit, attempted: store.state.fitAttempted.contains(model.id))
            Button("Convert…", systemImage: "arrow.triangle.2.circlepath") {
                store.send(.openConvert(model))
            }
            .controlSize(.small)
            Button("Publish…", systemImage: "icloud.and.arrow.up") {
                store.send(.openPublish(model))
            }
            .controlSize(.small)
            if model.isLoaded {
                Text("Loaded").foregroundStyle(.green)
            } else {
                Button(store.state.loading == model.id ? "Loading…" : "Load") { store.send(.load(model.id)) }
                    .disabled(!store.state.canLoad(model.id))
                Button("Delete", systemImage: "trash", role: .destructive, action: delete)
                    .labelStyle(.iconOnly)
            }
        }
    }
}

struct PublishRow: View {
    let job: PublishJobState
    let store: LibraryStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(job.repoId).font(.subheadline.weight(.medium)).lineLimit(1)
                Spacer()
                if let rate = HubTransferFormatting.rateAndETA(bytesPerSecond: job.bytesPerSecond, etaSeconds: job.etaSeconds), job.active {
                    Text(rate).font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
                Button(job.active ? "Cancel" : "Dismiss") { store.send(.cancelPublish(job.repoId)) }
            }
            ProgressView(value: job.fraction)
            if let error = job.error {
                Text(error).font(.caption).foregroundStyle(.red)
            } else if let url = job.publishedURL {
                Text(url).font(.caption).foregroundStyle(.green)
            } else {
                Text("\(ByteCountFormatter.string(fromByteCount: job.done, countStyle: .file)) of \(ByteCountFormatter.string(fromByteCount: job.total, countStyle: .file))")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

struct ConversionRow: View {
    let job: ConversionJobState
    let store: LibraryStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(job.outputId).font(.subheadline.weight(.medium)).lineLimit(1)
                Text(job.phase)
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.accentColor.opacity(0.16), in: .capsule)
                Spacer()
                if let kl0 = job.valKLBefore, let kl1 = job.valKLCurrent {
                    Text(String(format: "KL %.4f → %.4f", kl0, kl1))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Button("Cancel") { store.send(.cancelConversion(job.outputId)) }
            }
            ProgressView(value: job.fraction)
            Text(job.error ?? job.message)
                .font(.caption)
                .foregroundStyle(job.error != nil ? .red : .secondary)
        }
    }
}

struct DownloadRow: View {
    let id: String
    let download: Download
    let store: LibraryStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(id).lineLimit(1)
                Spacer()
                if let rate = HubTransferFormatting.rateAndETA(bytesPerSecond: download.bytesPerSecond, etaSeconds: download.etaSeconds) {
                    Text(rate)
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                if download.error != nil { Button("Retry") { store.send(.download(id)) } }
                Button("Cancel") { store.send(.cancelDownload(id)) }
            }
            ProgressView(value: download.fraction)
            Text(download.error ?? "\(ByteCountFormatter.string(fromByteCount: download.done, countStyle: .file)) of \(ByteCountFormatter.string(fromByteCount: download.total, countStyle: .file))")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

struct FitBadge: View {
    let fit: ModelFit?
    var attempted: Bool = true

    var body: some View {
        if let fit {
            let label: LocalizedStringKey = fit.canStreamExperts ? "Expert streaming" : (fit.fits ? "fits" : "does not fit")
            let tint: Color = fit.canStreamExperts ? .blue : (fit.fits ? .green : .red)
            Text(label)
                .font(.caption.weight(.medium))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(tint.opacity(0.18), in: .capsule)
                .accessibilityLabel(fit.canStreamExperts ? Text("Expert streaming") : (fit.fits ? Text("Fits on this Mac") : Text("Does not fit on this Mac")))
                .help(fit.warning ?? "\(ByteCountFormatter.string(fromByteCount: fit.requiredBytes, countStyle: .memory)) needed, \(ByteCountFormatter.string(fromByteCount: fit.availableBytes, countStyle: .memory)) available")
        } else if !attempted {
            Text("Fit unavailable")
                .font(.caption.weight(.medium))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Color.secondary.opacity(0.18), in: .capsule)
                .foregroundStyle(.secondary)
        } else {
            ProgressView().controlSize(.small).accessibilityLabel("Checking whether it fits")
        }
    }
}
