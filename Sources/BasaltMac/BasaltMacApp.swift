import BasaltApp
import BasaltAppCore
import BasaltArena
import Foundation
import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let model = BasaltMacApp.makeModel()
    var quickAsk: QuickAskController?
    var openMain: (@MainActor () -> Void)?
    private var hotKey: HotKey?
    private var services: ServiceProvider?
    private var pendingURLs: [URL] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard let model else { return }
        AppServices.model = model
        let services = ServiceProvider(model: model) { [weak self] in
            self?.openMain?()
            NSApplication.shared.activate()
        }
        (self.services, NSApplication.shared.servicesProvider) = (services, services)
        model.answered = { AnswerNotifications.post($0) }
        model.updateFound = { AnswerNotifications.postUpdate($0) }
        AnswerNotifications.request()
        let quickAsk = QuickAskController(model: model) { [weak self] in
            self?.openMain?()
            NSApplication.shared.activate()
        }
        self.quickAsk = quickAsk
        if UserDefaults.standard.object(forKey: "quickAsk") as? Bool ?? true { hotKey = HotKey { quickAsk.toggle() } }
        let initial = pendingURLs
        pendingURLs.removeAll()
        let override = services.applyLaunch(initial)
        let files = initial.filter(\.isFileURL)
        Task {
            await model.start(arguments: override)
            if !files.isEmpty { services.open(files) }
        }
        Task { await model.checkForUpdate() }
    }

    func applicationWillTerminate(_ notification: Notification) { hotKey?.unregister() }

    func application(_ application: NSApplication, open urls: [URL]) {
        if let services { services.open(urls) } else { pendingURLs.append(contentsOf: urls) }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let model, !model.engine.isIdle, !AppSettings.keepEngineOnQuit() else { return .terminateNow }
        Task {
            await model.stop()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}

struct MenuBarLabel: View {
    let delegate: AppDelegate
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Image(systemName: "cube.transparent")
            .accessibilityLabel("Basalt")
            .onAppear { delegate.openMain = { openWindow(id: "main") } }
    }
}

@main
struct BasaltMacApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @AppStorage(AppSettings.workspaceKey) private var mode: UIExperienceMode = .simple
    @State private var arenaStore = ArenaStore()
    @State private var settingsSearchModel = SettingsSearchModel()
    @State private var themeStudioModel = OKLCHThemeStudioModel()
    private var model: AppModel? { delegate.model }

    private var missingEngine: some View {
        ContentUnavailableView("The engine is missing", systemImage: "exclamationmark.triangle",
                               description: Text("Basalt.app carries its engine in Contents/Helpers/basalt. Set BASALT_HELPER to run from a build folder."))
    }

    private var restrictedWorkspace: some View {
        ContentUnavailableView("Choose another workspace in the main window", systemImage: "rectangle.3.group")
    }

    @ViewBuilder
    private func engineWindow<Content: View>(
        requiring capability: ModeCapabilityPolicy.Capability,
        @ViewBuilder content: (AppModel) -> Content
    ) -> some View {
        if !mode.policy.allows(capability) {
            restrictedWorkspace
        } else if let model {
            content(model)
        } else {
            missingEngine
        }
    }

    @SceneBuilder
    private var engineWindows: some Scene {
        Window("Benchmark History", id: "benchmark-history") {
            engineWindow(requiring: .monitor) { BenchmarkHistoryView(model: $0) }
        }
        Window("Monitor", id: "monitor") {
            engineWindow(requiring: .monitor) { MonitorView(store: $0.monitor) }
        }
        .keyboardShortcut("m", modifiers: [.command, .option])
        Window("Models", id: "library") {
            engineWindow(requiring: .launcher) { model in
                if mode.policy.allows(.studio) {
                    LibraryView(store: model.library)
                } else {
                    WorkspaceLauncher(model: model, presets: false)
                }
            }
        }
        .keyboardShortcut("l", modifiers: [.command, .option])
        Window("Weight Observatory", id: "observatory") {
            engineWindow(requiring: .observatory) { ObservatoryRootView(store: $0.observatory) }
        }
        .keyboardShortcut("o", modifiers: [.command, .option])
        Window("Compose Profiles", id: "compose") {
            engineWindow(requiring: .launcher) { model in
                if mode.policy.allows(.rawCompose) {
                    ComposeProfilesView(store: model.composeProfiles)
                } else {
                    WorkspaceLauncher(model: model, presets: true)
                }
            }
        }
        .keyboardShortcut("c", modifiers: [.command, .option])
        Window("AskAI / TalkAI", id: "ask-talk-overlay") {
            engineWindow(requiring: .chat) { AskTalkOverlayHost(model: $0) }
        }
        .keyboardShortcut("k", modifiers: [.command, .option])
        Window("Fine-Tuning Studio", id: "finetune-studio") {
            engineWindow(requiring: .studio) { FineTuningStudioView(model: $0) }
        }
        Window("Distillation & Compose", id: "distill-studio") {
            engineWindow(requiring: .studio) { DistillationAndComposeStudioView(store: $0.studioStores.composeBuilder, model: $0) }
        }
        Window("Distillation Runs", id: "distill-runs") {
            engineWindow(requiring: .studio) { model in
                DistillationRunsWindowContent(model: model)
            }
        }
        Window("Corpus Mix Selector", id: "corpus-selector") {
            engineWindow(requiring: .studio) { model in
                CorpusSelectorWindowContent(model: model)
            }
        }
        Window("Pro Workstation", id: "pro-workstation") {
            engineWindow(requiring: .rawCompose) { ProWorkstationView(store: $0.studioStores.proWorkstation, model: $0) }
        }
    }

    var body: some Scene {
        WindowGroup("Basalt", id: "main") {
            if let model {
                RootView(model: model).frame(minWidth: 720, minHeight: 480)
            } else {
                missingEngine
            }
        }
        .commands { WorkspaceCommands() }
        Window("Arena", id: "arena") {
            if mode.policy.allows(.studio) || mode.policy.allows(.labsPreview) {
                ArenaRootView(store: arenaStore)
            } else {
                restrictedWorkspace
            }
        }
        .keyboardShortcut("a", modifiers: [.command, .option])
        engineWindows
        Window("Settings Search", id: "settings-search") {
            if mode.policy.allows(.studio) {
                SettingsSearchView(model: settingsSearchModel)
            } else {
                restrictedWorkspace
            }
        }
        .keyboardShortcut("/", modifiers: [.command, .option])
        Window("OKLCH Theme Studio", id: "theme-studio") {
            OKLCHThemeStudioView(model: themeStudioModel)
        }
        .keyboardShortcut("t", modifiers: [.command, .option])
        Window("Welcome Wizard", id: "welcome-wizard") {
            if let model {
                WelcomeWizardView(model: model.welcomeWizardModel)
            }
        }
        .keyboardShortcut("w", modifiers: [.command, .option])
        MenuBarExtra {
            if let model { MenuBarContent(model: model) { delegate.quickAsk?.toggle() } }
        } label: {
            MenuBarLabel(delegate: delegate)
        }
        .menuBarExtraStyle(.window)
        Settings { SettingsView(keychain: .live(), model: delegate.model) { arguments in await delegate.model?.switchEngine(arguments, forceRestart: true) } }
    }

    static func makeModel() -> AppModel? {
        guard let helper = helperURL() else { return nil }
        let model = UserDefaults.standard.string(forKey: "model") ?? AppModel.defaultModel
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appending(path: "Basalt")
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        let metallib = Bundle.main.bundleURL.appending(path: "Contents/Resources/mlx.metallib")
        let names = (UserDefaults.standard.string(forKey: CloudKeys.defaultsKey) ?? "").split(separator: "\n").map(String.init)
        var environment = CloudKeys.environment(names, keychain: .live())
        if FileManager.default.fileExists(atPath: metallib.path) { environment["BASALT_METALLIB"] = metallib.path }
        return try? AppModel(
            launch: HelperLaunch(executable: helper, arguments: EngineChoice.arguments(model: model, compose: UserDefaults.standard.string(forKey: EngineChoice.composeKey)), environment: environment), model: model,
            storeURL: support.appending(path: "Conversations.store"))
    }

    static func helperURL() -> URL? {
        let inBundle = Bundle.main.bundleURL.pathExtension == "app"
        let candidates = [
            ProcessInfo.processInfo.environment["BASALT_HELPER"].map { URL(fileURLWithPath: $0) },
            inBundle ? Bundle.main.bundleURL.appending(path: "Contents/Helpers/basalt") : nil,
            inBundle ? nil : Bundle.main.executableURL?.deletingLastPathComponent().appending(path: "Basalt"),
        ]
        return candidates.compactMap { $0 }.first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }
}

private struct AskTalkOverlayHost: View {
    let model: AppModel
    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismissWindow) private var dismissWindow

    var body: some View {
        AskAITalkAIOverlayView(
            viewModel: model.askTalkViewModel,
            onPromote: {
                openWindow(id: "main")
                dismissWindow(id: "ask-talk-overlay")
                Task { await model.promoteAskTalkOverlay() }
            },
            onClose: {
                model.askTalkViewModel.close()
                dismissWindow(id: "ask-talk-overlay")
            }
        )
    }
}
