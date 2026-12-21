import BasaltApp
import BasaltAppCore
import BasaltCore
import BasaltServer
import Foundation
import Testing

@Suite("BasaltApp workspace modes")
struct BasaltAppWorkspaceModeTests {
    @Test(arguments: UIExperienceMode.allCases)
    func capabilityMatrix(_ mode: UIExperienceMode) {
        let expected: Set<ModeCapabilityPolicy.Capability> = switch mode {
        case .simple: [.chat, .launcher]
        case .advanced: [.chat, .launcher, .studio, .monitor]
        case .pro: [.chat, .launcher, .studio, .monitor, .inspector, .observatory, .rawCompose]
        case .labs: [.labsPreview]
        }
        let visible = ModeCapabilityPolicy.Capability.allCases.filter { mode.policy.allows($0) }
        #expect(Set(visible) == expected)
    }

    @Test
    func sceneWinsAndUnknownPreferencesFallBackToSimple() throws {
        let name = "workspace-test-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }
        defaults.set("unknown", forKey: AppSettings.workspaceKey)
        #expect(AppSettings.workspaceMode(in: defaults) == .simple)
        AppSettings.setKeepEngineOnQuit(true, in: defaults)
        for mode in UIExperienceMode.allCases {
            AppSettings.setWorkspaceMode(mode, in: defaults)
            #expect(AppSettings.workspaceMode(in: defaults) == mode)
            #expect(AppSettings.keepEngineOnQuit(in: defaults))
            #expect(UIExperienceMode.restored(scene: "bad", preference: mode.rawValue) == mode)
            #expect(UIExperienceMode.restored(scene: "advanced", preference: mode.rawValue) == .advanced)
        }
        #expect(UIExperienceMode.restored(scene: nil, preference: nil) == .simple)
    }

    @Test("Opening the launchers and Labs preserves engine selection and rejects oversized models")
    @MainActor
    func launcherWindows() throws {
        let model = try AppViewRenderTests.model()
        let profiles = model.composeProfiles.state
        let library = model.library
        let empty = AppViewRenderTests.render(WorkspaceLauncher(model: model, presets: false))
        #expect(empty.width >= 480 && empty.height >= 340)
        library.send(.listed([
            LibraryModel(id: "org/model", sizeBytes: 1, isLoaded: true),
            LibraryModel(id: "org/large", sizeBytes: 4, isLoaded: false),
            LibraryModel(id: "org/small", sizeBytes: 1, isLoaded: false),
        ]))
        let streaming = FitLevel.moeTieredStreaming.rawValue
        library.send(.fitted("org/large", ModelFit(fits: false, level: streaming, requiredBytes: 4, availableBytes: 2)))
        library.send(.fitted("org/small", ModelFit(fits: true, level: streaming, requiredBytes: 1, availableBytes: 2)))
        for presets in [false, true] {
            let size = AppViewRenderTests.render(WorkspaceLauncher(model: model, presets: presets))
            #expect(size.width >= 480 && size.height >= 340)
        }
        #expect(AppViewRenderTests.render(LabsPreview()).width > 0)
        #expect(!library.state.canLoad("org/large"))
        #expect(library.state.canLoad("org/small"))
        #expect(library.state.loading == nil)
        #expect(model.configuredModel == "org/model")
        #expect(model.composeProfiles.state == profiles)
    }

    @Test
    func dashboardAndChatExposeSameChoicesInShortcutOrder() throws {
        #expect(WebAdminI18n.verifyParity().isEmpty)
        let choices = UIExperienceMode.allCases.map(\.rawValue)
        #expect(choices == ["simple", "advanced", "pro", "labs"])
        for page in [WebAdminAssets.dashboardHTML, WebAdminAssets.chatHTML] {
            let modes = page.components(separatedBy: "data-mode=\"").dropFirst().map { String($0.prefix { $0 != "\"" }) }
            #expect(modes == choices)
            for key in choices + ["title", "preview", "forge", "compression", "shield"] {
                #expect(page.contains("data-i18n=\"workspace.\(key)\""))
                for locale in ["en", "ru"] {
                    let text = try #require(WebAdminI18n.locales[locale]?["workspace.\(key)"])
                    #expect(!text.isEmpty)
                }
            }
        }
    }
}
