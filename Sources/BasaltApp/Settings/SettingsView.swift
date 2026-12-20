import BasaltAppCore
import BasaltCore
import ServiceManagement
import SwiftUI

public struct SettingsView: View {
    @AppStorage(AppSettings.workspaceKey) private var mode: UIExperienceMode = .simple
    let keychain: KeychainClient
    let model: AppModel?
    let restart: @MainActor ([String]) async -> Void

    public init(
        keychain: KeychainClient,
        model: AppModel? = nil,
        restart: @escaping @MainActor ([String]) async -> Void = { _ in }
    ) {
        (self.keychain, self.model, self.restart) = (keychain, model, restart)
    }

    public var body: some View {
        TabView {
            Tab("General", systemImage: "gearshape") { GeneralSettings(model: model) }
            if mode.policy.allows(.rawCompose) {
                Tab("Engine", systemImage: "cpu") { EngineSettings(restart: restart) }
            }
            if mode.policy.allows(.studio) {
                Tab("Cloud Keys", systemImage: "key") { CloudKeySettings(keychain: keychain) }
            }
        }
        .frame(width: 480)
    }
}

struct GeneralSettings: View {
    let model: AppModel?
    @AppStorage("model") private var selectedModel = AppModel.defaultModel
    @AppStorage(AppSettings.keepEngineOnQuitKey) private var keepEngineOnQuit = false
    @AppStorage("quickAsk") private var quickAsk = true
    @AppStorage(UpdateCheck.enabledKey) private var checkUpdates = true
    @AppStorage(UpdateCheck.autoInstallKey) private var autoInstallUpdates = true
    @State private var openAtLogin = SMAppService.mainApp.status == .enabled
    @State private var loginError: String?
    @State private var standaloneUpdate: AvailableUpdate?
    @State private var standaloneChecking = false
    @State private var standaloneStatus: UpdateNoticeState.CheckStatus = .idle
    @State private var showingReleaseNotes = false

    private var activeUpdate: AvailableUpdate? { model?.update ?? standaloneUpdate }
    private var isChecking: Bool { model?.isCheckingForUpdate ?? standaloneChecking }
    private var checkStatus: UpdateNoticeState.CheckStatus { model?.updateNotice.checkStatus ?? standaloneStatus }
    private var selfUpdatePhase: SelfUpdatePhase { model?.selfUpdatePhase ?? .idle }

    var body: some View {
        Form {
            TextField("Model", text: $selectedModel)
            Text("The engine loads this model at its next start.").font(.caption).foregroundStyle(.secondary)
            Toggle("Keep the engine running on quit", isOn: $keepEngineOnQuit)
            Toggle("Quick ask on ⌥Space", isOn: $quickAsk)
            Toggle("Open at login", isOn: $openAtLogin)
                .onChange(of: openAtLogin) { _, on in
                    do {
                        try on ? SMAppService.mainApp.register() : SMAppService.mainApp.unregister()
                        loginError = nil
                    } catch {
                        (loginError, openAtLogin) = (error.localizedDescription, SMAppService.mainApp.status == .enabled)
                    }
                }
            if let loginError { Text(loginError).font(.caption).foregroundStyle(.red) }
            Section("Updates") {
                LabeledContent("Current version") {
                    Text(verbatim: "v\(HealthResponse.version)").monospaced()
                }
                Toggle("Check GitHub for new versions once a day", isOn: $checkUpdates)
                Toggle("Automatically download and install updates", isOn: $autoInstallUpdates)
                HStack(spacing: 10) {
                    Button("Check for Updates Now") {
                        Task { await checkNow() }
                    }
                    .disabled(isChecking)
                    if isChecking {
                        ProgressView().controlSize(.small)
                    }
                    if activeUpdate != nil {
                        Button("What's New…") { showingReleaseNotes = true }
                    }
                }
                statusView
                selfUpdateStatusView
            }
        }
        .padding(20)
        .sheet(isPresented: $showingReleaseNotes) {
            if let update = activeUpdate {
                ReleaseNotesSheet(
                    update: update,
                    selfUpdatePhase: selfUpdatePhase,
                    onInstallAndRestart: model.map { activeModel in
                        { Task { await activeModel.installAndRestart() } }
                    }
                ) {
                    showingReleaseNotes = false
                }
            }
        }
    }

    @ViewBuilder
    private var statusView: some View {
        switch checkStatus {
        case .idle:
            if let last = model?.lastUpdateCheck {
                Text("Last checked: \(last.formatted(date: .abbreviated, time: .shortened))")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        case .checking:
            Text("Checking for updates…")
                .font(.caption)
                .foregroundStyle(.secondary)
        case .upToDate:
            Text("Up to date")
                .font(.caption)
                .foregroundStyle(.secondary)
        case .updateAvailable(let version):
            Text("Update available: \(version)")
                .font(.caption.weight(.medium))
                .foregroundStyle(Color.accentColor)
        case .failed:
            Text("Could not check for updates.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private var selfUpdateStatusView: some View {
        switch selfUpdatePhase {
        case .idle, .checking:
            EmptyView()
        case .downloading(let progress):
            VStack(alignment: .leading, spacing: 4) {
                Text("Downloading update… \(Int((progress * 100).rounded()))%")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                ProgressView(value: progress)
                    .progressViewStyle(.linear)
            }
        case .verifying:
            Text("Verifying update…")
                .font(.caption)
                .foregroundStyle(.secondary)
        case .readyToRestart(let version, _):
            HStack(spacing: 10) {
                Text("Update ready: v\(version)")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(Color.green)
                if let model {
                    Button {
                        Task { await model.installAndRestart() }
                    } label: {
                        Text("Install & Restart")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Color.white)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(Color.accentColor, in: .capsule)
                    }
                    .buttonStyle(.plain)
                }
            }
        case .installed(let version):
            Text("Basalt \(version) installed")
                .font(.caption.weight(.medium))
                .foregroundStyle(Color.green)
        case .failed(let message):
            Text("Update failed: \(message)")
                .font(.caption)
                .foregroundStyle(Color.orange)
        }
    }

    private func checkNow() async {
        if let model {
            await model.checkForUpdate(force: true)
            return
        }
        standaloneChecking = true
        standaloneStatus = .checking
        let found = await UpdateCheck.latest()
        standaloneChecking = false
        standaloneUpdate = found
        standaloneStatus = found.map { .updateAvailable($0.version) } ?? .upToDate
    }
}

struct CloudKeySettings: View {
    let keychain: KeychainClient
    @AppStorage(CloudKeys.defaultsKey) private var stored = ""
    @State private var name = ""
    @State private var value = ""

    var names: [String] { stored.split(separator: "\n").map(String.init) }

    var body: some View {
        Form {
            Section {
                ForEach(names, id: \.self) { key in
                    HStack {
                        Text(key).monospaced()
                        Spacer()
                        Button("Remove", role: .destructive) {
                            keychain.delete(key)
                            stored = names.filter { $0 != key }.joined(separator: "\n")
                        }
                    }
                }
            } footer: {
                Text("Kept in the Keychain and given to the engine as environment variables at its next start, for compose cloud models.").font(.caption)
            }
            HStack {
                TextField("Variable", text: $name, prompt: Text("OPENROUTER_API_KEY")).monospaced()
                SecureField("Key", text: $value)
                Button("Add") {
                    guard keychain.write(name, value) else { return }
                    stored = (names.filter { $0 != name } + [name]).joined(separator: "\n")
                    (name, value) = ("", "")
                }
                .disabled(!CloudKeys.isName(name) || value.isEmpty)
            }
        }
        .padding(20)
    }
}

struct EngineSettings: View {
    let restart: @MainActor ([String]) async -> Void
    @AppStorage(EngineChoice.modelKey) private var model = AppModel.defaultModel
    @AppStorage(EngineChoice.composeKey) private var compose = ""
    @State private var choosing = false

    var arguments: [String] { EngineChoice.arguments(model: model, compose: compose) }

    private var detectedTier: ComposeMemoryTier {
        ComposeMemoryTier.detect()
    }

    var body: some View {
        Form {
            Picker("Run", selection: Binding(
                get: { compose.isEmpty ? 0 : 1 },
                set: {
                    if $0 == 0 {
                        compose = ""
                    } else if compose.isEmpty {
                        compose = "\(detectedTier.rawValue)-\(ComposeProfileArchetype.dailyChat.rawValue)"
                    }
                }
            )) {
                Text("One model").tag(0)
                Text("A compose system").tag(1)
            }
            if compose.isEmpty {
                LabeledContent("Model", value: model)
            } else {
                Picker("Bundled Profile", selection: $compose) {
                    Section("Recommended for this Mac") {
                        ForEach(ComposeProfileCatalog.profiles(for: detectedTier)) { profile in
                            Text(verbatim: "\(profile.id) (~" + String(format: "%.1f GB", profile.estimatedResidentGB) + ")").tag(profile.id)
                        }
                    }
                    ForEach(ComposeMemoryTier.allCases.filter { $0 != detectedTier }) { tier in
                        Section(LocalizedStringKey(tier.displayTitle)) {
                            ForEach(ComposeProfileCatalog.profiles(for: tier)) { profile in
                                Text(verbatim: profile.id).tag(profile.id)
                            }
                        }
                    }
                    if ComposeProfileCatalog.resolve(id: compose) == nil && !compose.isEmpty {
                        Text(verbatim: compose).tag(compose)
                    }
                }
                LabeledContent("Compose file", value: compose)
                Button("Choose Another…") { choosing = true }
            }
            Text("basalt \(arguments.joined(separator: " "))").font(.caption.monospaced()).foregroundStyle(.secondary)
            Button("Restart the Engine with This") { Task { await restart(arguments) } }
        }
        .padding(20)
        .fileImporter(isPresented: $choosing, allowedContentTypes: [.yaml, .data]) { result in
            if let url = try? result.get() { compose = url.path }
        }
    }
}
