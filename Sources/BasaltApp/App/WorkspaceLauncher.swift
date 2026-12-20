import BasaltAppCore
import BasaltCore
import SwiftUI

public struct WorkspaceLauncher: View {
    let model: AppModel
    let presets: Bool

    public init(model: AppModel, presets: Bool) {
        self.model = model
        self.presets = presets
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if presets { presetCards } else { libraryCards }
            }
            .padding(20)
        }
        .frame(minWidth: 480, minHeight: 340)
        .onAppear {
            if !presets { model.library.send(.appeared) }
        }
    }

    @ViewBuilder
    private var presetCards: some View {
        let state = model.composeProfiles.state
        Text("Recommended for this Mac").font(.title2.bold())
        if let message = state.problem { Text(message).foregroundStyle(.red) }
        ForEach(ComposeProfileCatalog.recommended(for: state.detectedRAMGB)) { profile in
            if profile.archetype != .researchXray && profile.archetype != .hybridCloud {
                HStack {
                    VStack(alignment: .leading, spacing: 5) {
                        Label(LocalizedStringKey(profile.archetype.titleKey), systemImage: profile.archetype.symbolName)
                            .font(.headline)
                        Text(verbatim: profile.primaryModel).foregroundStyle(.secondary).lineLimit(2)
                    }
                    Spacer()
                    if state.activeCompose == profile.id {
                        Label("Active", systemImage: "checkmark")
                    } else {
                        Button(state.applyingID == profile.id ? "Loading…" : "Run") {
                            model.composeProfiles.send(.activate(profile.id))
                        }
                        .disabled(state.applyingID != nil)
                        .adaptiveGlassButton(prominent: true)
                    }
                }
                .padding(14)
                .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
            }
        }
    }

    @ViewBuilder
    private var libraryCards: some View {
        let state = model.library.state
        Text("Models").font(.title2.bold())
        if let problem = state.problem { Text(problem).foregroundStyle(.red) }
        ForEach(state.downloads.keys.sorted(), id: \.self) { id in
            if let download = state.downloads[id] {
                DownloadRow(id: id, download: download, store: model.library)
            }
        }
        if state.models.isEmpty {
            Button("Download recommended model", systemImage: "arrow.down.circle") {
                model.library.send(.download(AppModel.defaultModel))
            }
            .disabled(state.downloads[AppModel.defaultModel]?.active == true)
        }
        ForEach(state.models) { item in
            HStack {
                Text(verbatim: item.id).lineLimit(2)
                Spacer()
                if let fit = state.fits[item.id] {
                    Text(fit.level == FitLevel.moeTieredStreaming.rawValue ? "Expert streaming" :
                        (fit.fits ? "Fits in memory" : "Too large"))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                } else if !state.fitAttempted.contains(item.id) {
                    Text("Fit unavailable")
                } else {
                    FitBadge(fit: nil)
                }
                if item.isLoaded {
                    Label("Loaded", systemImage: "checkmark")
                } else {
                    Button(state.loading == item.id ? "Loading…" : "Load") { model.library.send(.load(item.id)) }
                        .disabled(!state.canLoad(item.id))
                        .adaptiveGlassButton(prominent: true)
                }
            }
            .padding(14)
            .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
        }
    }
}
