import AppKit
import BasaltCore
import Foundation
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore

@Suite("BasaltMac SwiftUI Pro upgrade: AskAI/TalkAI, Anti-Jitter Menubar, SettingsSearch, OKLCH Theme Studio, Welcome Wizard (#1337)")
struct BasaltMacSwiftUIPro1337Tests {
    @Test("PromptPlaceholderResolver expands all 9 tokens once without recursive expansion")
    func placeholderResolution() {
        let fixedDate = Date(timeIntervalSince1970: 1_765_621_500)
        let ctx = PromptPlaceholderContext(
            clock: PromptClockContext(
                date: fixedDate,
                timeZone: TimeZone(secondsFromGMT: 0) ?? .current,
                locale: Locale(identifier: "en_US_POSIX")
            ),
            language: "ru",
            activeApp: "Xcode",
            activeModel: "mlx-community/gemma-4-12B-it-qat-4bit",
            clipboard: "Текст {{date}} literal"
        )
        let template = "{{datetime}}|{{date}}|{{time}}|{{weekday}}|{{timezone}}|{{language}}|{{app}}|{{model}}|{{clipboard}}|{{unknown}}"
        let output = PromptPlaceholderResolver.resolve(template, context: ctx)
        #expect(output.contains("2025-12-13 10:25"))
        #expect(output.contains("Saturday"))
        #expect(output.contains("ru|Xcode|mlx-community/gemma-4-12B-it-qat-4bit"))
        #expect(output.contains("Текст {{date}} literal"))
        #expect(output.contains("{{unknown}}"))
    }

    @Test("HotKeyBinding validates modifiers and formats macOS glyph labels")
    func hotKeyBindingValidation() {
        #expect(HotKeyBinding.defaultAskAI.isValid)
        #expect(HotKeyBinding.defaultAskAI.displayLabel == "⌥Space")
        #expect(HotKeyBinding.defaultTalkAI.displayLabel == "⌥⇧Space")
        let invalid = HotKeyBinding(keyCode: 49, keyLabel: "Space", modifiers: [])
        #expect(!invalid.isValid)
        let full = HotKeyBinding(keyCode: 40, keyLabel: "K", modifiers: [.control, .option, .shift, .command])
        #expect(full.displayLabel == "⌃⌥⇧⌘K")
    }

    @MainActor
    @Test("AskAITalkAIViewModel streams via REST EngineClient and cleanly cancels on Escape")
    func askAITalkAILifecycle() async throws {
        let client = EngineClient(
            chat: { _ in
                AsyncThrowingStream { continuation in
                    continuation.yield(.text("Hello "))
                    continuation.yield(.text("Basalt"))
                    continuation.finish()
                }
            },
            health: { true },
            stats: { ServerTelemetrySnapshot() }
        )
        let vm = AskAITalkAIViewModel(
            placeholderContext: PromptPlaceholderContext(clipboard: "Swift 6.4"),
            engineProvider: { client },
            captureScreen: { Data([0x89, 0x50, 0x4E, 0x47]) }
        )
        vm.applyQuickCommand(OverlayQuickCommand.defaults[0])
        #expect(vm.draft.contains("Swift 6.4"))
        await vm.captureScreen()
        #expect(vm.screenCaptureBytes?.count == 4)
        vm.submit()
        for _ in 0..<20 where vm.isStreaming {
            await Task.yield()
        }
        #expect(vm.reply == "Hello Basalt")
        vm.switchMode(.talkAI)
        #expect(vm.mode == .talkAI)
        vm.toggleVoiceListening()
        #expect(vm.isListening)
        vm.handleEscape()
        #expect(vm.lifecycle == .closed)
        #expect(!vm.isListening && !vm.isStreaming)
    }

    @Test("BinaryUnitFormatter separates binary GiB from decimal GB and evaluates iogpu.wired_limit_mb")
    func binaryUnitsAndHardwareDiagnostic() {
        let oneGiB: Int64 = 1_073_741_824
        #expect(BinaryUnitFormatter.gibibytes(oneGiB) == "1.0 GiB")
        #expect(BinaryUnitFormatter.decimalGigabytes(1_000_000_000) == "1.0 GB")
        #expect(BinaryUnitFormatter.decimalGigabytes(oneGiB) == "1.1 GB")
        #expect(BinaryUnitFormatter.memoryRatio(usedBytes: 12 * oneGiB, ceilingBytes: 24 * oneGiB) == "12.0 GiB / 24.0 GiB")

        let notice = HardwareDiagnosticNotice.evaluate(wiredLimitMB: 12_288, physicalRAMGB: 24)
        #expect(notice != nil)
        #expect(notice?.sysctlCommand == "sudo sysctl iogpu.wired_limit_mb=19660")
        #expect(HardwareDiagnosticNotice.evaluate(wiredLimitMB: 20_000, physicalRAMGB: 24) == nil)
    }

    @MainActor
    @Test("AntiJitterMenuBarModel debounces jitter and strictly gates polling by visibility and auth")
    func antiJitterPollingAndDebounce() async {
        let start = Date(timeIntervalSince1970: 1_000)
        var debouncer = TelemetryDebouncer(minIntervalSeconds: 0.5, smoothingAlpha: 0.5, tpsHysteresis: 0.5)
        let s1 = AntiJitterTelemetrySample(
            tokensPerSecond: 42.0,
            load: TelemetryResourceLoad(gpuActiveBytes: 8_589_934_592, umaCeilingBytes: 25_769_803_776, gpuUtilizationPercent: 33, cpuUtilizationPercent: 20),
            prefillRequests: 0,
            activeRequests: 1
        )
        let s2 = AntiJitterTelemetrySample(
            tokensPerSecond: 42.3,
            load: TelemetryResourceLoad(gpuActiveBytes: 8_589_934_592, umaCeilingBytes: 25_769_803_776, gpuUtilizationPercent: 34, cpuUtilizationPercent: 20),
            prefillRequests: 0,
            activeRequests: 1
        )
        let s3 = AntiJitterTelemetrySample(
            tokensPerSecond: 60.0,
            load: TelemetryResourceLoad(gpuActiveBytes: 9_663_676_416, umaCeilingBytes: 25_769_803_776, gpuUtilizationPercent: 40, cpuUtilizationPercent: 25),
            prefillRequests: 1,
            activeRequests: 2
        )
        #expect(debouncer.ingest(s1, at: start).tokensPerSecond == 42.0)
        #expect(debouncer.ingest(s2, at: start.addingTimeInterval(0.2)).tokensPerSecond == 42.0)
        #expect(debouncer.ingest(s2, at: start.addingTimeInterval(1.0)).tokensPerSecond == 42.0)
        let updated = debouncer.ingest(s3, at: start.addingTimeInterval(1.6))
        #expect(updated.tokensPerSecond > 45.0)
        #expect(updated.badgeSummary == "1 PP · 2 req")

        var snapshot = ServerTelemetrySnapshot()
        snapshot.tokensPerSecond = 84.5
        snapshot.totalRAMGB = 24
        snapshot.availableRAMGB = 12
        snapshot.gpuActiveBytes = 10_737_418_240
        snapshot.activeRequests = 1

        let capturedSnapshot = snapshot
        let model = AntiJitterMenuBarModel(
            hasAuthenticatedEndpoint: false,
            statsProvider: { capturedSnapshot }
        )
        #expect(!model.gate.shouldPoll)
        await model.refreshOnce()
        #expect(model.sample.tokensPerSecond == 0)
        model.setAuthenticated(true)
        #expect(!model.gate.shouldPoll)
        model.setPopoverVisible(true)
        #expect(model.gate.shouldPoll)
        await model.refreshOnce()
        #expect(model.sample.tokensPerSecond == 84.5)
        model.setPopoverVisible(false)
        #expect(!model.gate.shouldPoll)
    }

    @Test("SettingsSearchIndex ranks fuzzy English and Russian queries and resolves port conflicts")
    func settingsSearchAndUtilities() {
        let oklch = SettingsSearchIndex.search(query: "oklch")
        #expect(oklch.first?.item.id == "appearance.oklch-studio")
        let russian = SettingsSearchIndex.search(query: "прокси")
        #expect(russian.first?.item.pane == .network)
        let subsequence = SettingsSearchIndex.search(query: "htk")
        #expect(subsequence.contains { $0.item.pane == .hotkeys })
        let filtered = SettingsSearchIndex.search(query: "", paneFilter: .security)
        #expect(filtered.allSatisfy { $0.item.pane == .security })
        #expect(PortConflictResolver.resolve(preferred: 8_080, occupied: [8_080, 8_081]) == 8_082)
        #expect(SecurityKeyMasker.mask("bslt_1234567890abcd") == "bslt••••••••abcd")
    }

    @Test("OKLCHThemeGenerator preserves WCAG 4.5:1 text and 3:1 accent contrast across all Light and Dark palettes")
    func oklchThemeContrastGuarantees() {
        let black = SRGBColor(red: 0, green: 0, blue: 0)
        let white = SRGBColor(red: 1, green: 1, blue: 1)
        #expect(abs(OKLCHMath.contrastRatio(foreground: black, background: white) - 21.0) < 0.05)

        let probe = OKLCHColor(lightness: 0.62, chroma: 0.14, hue: 240)
        let roundTrip = OKLCHMath.fromSRGB(OKLCHMath.toSRGB(probe))
        #expect(abs(roundTrip.lightness - probe.lightness) < 0.02)

        for preset in OKLCHThemeSeed.presets {
            let light = OKLCHThemeGenerator.lightPalette(from: preset)
            let dark = OKLCHThemeGenerator.darkPalette(derivedFrom: preset)
            #expect(light.passesAllWCAG, "Light preset \(preset.id) failed WCAG")
            #expect(dark.passesAllWCAG, "Dark preset \(preset.id) failed WCAG")
        }

        let extreme = OKLCHThemeSeed(accentLightness: 0.84, accentChroma: 0.28, accentHue: 95, enhancedReadability: true)
        let lightExtreme = OKLCHThemeGenerator.lightPalette(from: extreme)
        let darkExtreme = OKLCHThemeGenerator.darkPalette(derivedFrom: extreme)
        #expect(lightExtreme.passesAllWCAG && darkExtreme.passesAllWCAG)
        #expect(lightExtreme.captionMinPointSize == 12.0 && darkExtreme.captionMinPointSize == 12.0)
    }
}

extension BasaltMacSwiftUIPro1337Tests {
    @MainActor
    @Test("WelcomeWizardModel completes 3-step REST server check, model download, and quick test")
    func welcomeWizardEndToEndFlow() async {
        let client = EngineClient(
            chat: { _ in
                AsyncThrowingStream { continuation in
                    continuation.yield(.text("Apple Silicon unified memory lets CPU and GPU share one high-bandwidth pool."))
                    continuation.finish()
                }
            },
            health: { true },
            stats: { ServerTelemetrySnapshot() }
        )
        let library = LibraryClient(
            models: { [] },
            fit: { _ in ModelFit(fits: true, level: "comfortable", requiredBytes: 1, availableBytes: 2, warning: nil) },
            load: { _ in },
            download: { _, progress in
                progress(50, 100)
                progress(100, 100)
            },
            delete: { _ in }
        )
        let wizard = WelcomeWizardModel(
            availableRAMBytes: 24 * 1_073_741_824,
            engineProvider: { client },
            libraryProvider: { library },
            occupiedPortsProvider: { [8_080] }
        )
        await wizard.checkServer()
        if case .portConflict(let port, let suggested) = wizard.state.serverStatus {
            #expect(port == 8_080 && suggested == 8_081)
            wizard.send(.applySuggestedPort(suggested))
        } else {
            Issue.record("Expected port conflict on 8080")
        }
        await wizard.checkServer()
        #expect(wizard.state.serverStatus.isHealthy)
        wizard.send(.nextStep)
        #expect(wizard.state.step == .modelSetup)
        await wizard.downloadSelectedModel()
        #expect(wizard.state.canAdvance)
        wizard.send(.nextStep)
        #expect(wizard.state.step == .quickTest)
        await wizard.runQuickTest()
        #expect(wizard.state.quickTestStatus.isSucceeded)
        wizard.send(.complete)
        #expect(wizard.state.isCompleted)
    }

    @MainActor
    @Test("All 5 SwiftUI Pro views render cleanly in both Light and Dark modes without blank frames")
    func renderLightAndDarkVisualSnapshots() throws {
        let exportDir = ProcessInfo.processInfo.environment["BASALT_1337_SNAPSHOT_DIR"]
            .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
        if let exportDir {
            try FileManager.default.createDirectory(at: exportDir, withIntermediateDirectories: true)
        }
        let scenes = Self.makeProSnapshotScenes()
        for item in scenes {
            for variant in [TraitVariant.lightStandard, TraitVariant.darkStandard] {
                let spec = VisualSceneSpec(id: .settingsTabs, width: item.width, height: item.height)
                let bitmap = try OffscreenSceneRenderer.render(
                    item.view,
                    spec: spec,
                    variant: variant,
                    desktopBackdrop: item.desktopBackdrop
                )
                #expect(bitmap.width == item.width * spec.scale)
                #expect(bitmap.height == item.height * spec.scale)
                let varied = Self.hasVisualVariance(bitmap.rgba.bytes)
                #expect(varied, "\(item.slug)-\(variant.scheme.rawValue) rendered flat")
                if let exportDir {
                    let filename = "\(item.slug)-\(variant.scheme.rawValue).png"
                    try bitmap.png.write(to: exportDir.appendingPathComponent(filename))
                }
            }
        }
    }

    @MainActor
    private static func makeProSnapshotScenes() -> [(slug: String, width: Int, height: Int, desktopBackdrop: Bool, view: AnyView)] {
        let askVM = AskAITalkAIViewModel(
            modelID: "mlx-community/gemma-4-12B-it-qat-4bit",
            placeholderContext: PromptPlaceholderContext(activeApp: "Xcode", clipboard: "Actor isolation")
        )
        askVM.draft = "Summarize {{clipboard}} in {{app}}"
        askVM.reply = "Swift 6.4 actors isolate mutable state so UI view models stay strictly @MainActor and race-free."

        let menuSample = AntiJitterTelemetrySample(
            tokensPerSecond: 78.4,
            load: TelemetryResourceLoad(
                gpuActiveBytes: 11_811_160_064,
                umaCeilingBytes: 25_769_803_776,
                gpuUtilizationPercent: 68,
                cpuUtilizationPercent: 24
            ),
            prefillRequests: 1,
            activeRequests: 2,
            prefillProgress: [PrefillRequestProgress(id: "req-42", promptTokens: 4_096, processedTokens: 2_867, tokensPerSecond: 1_240)],
            diagnostic: HardwareDiagnosticNotice(currentWiredLimitMB: 12_288, recommendedWiredLimitMB: 19_660, physicalRAMGB: 24)
        )
        let menuModel = AntiJitterMenuBarModel(activeModelID: "mlx-community/gemma-4-12B-it-qat-4bit", initialSample: menuSample)
        let menuComposite = VStack(spacing: 12) {
            AntiJitterMenuBarLabel(sample: menuSample)
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(.quaternary, in: .capsule)
            AntiJitterMenuBarPopoverView(model: menuModel)
        }
        .padding(12)

        let searchModel = SettingsSearchModel()
        searchModel.query = "oklch"

        let studioModel = OKLCHThemeStudioModel(seed: OKLCHThemeSeed.presets[0])

        let wizardModel = WelcomeWizardModel(availableRAMBytes: 24 * 1_073_741_824)
        wizardModel.send(.serverHealthy(version: HealthResponse.version, port: 8_080))
        wizardModel.send(.selectStep(.modelSetup))
        wizardModel.send(.modelsSynced(["mlx-community/gemma-4-12B-it-qat-4bit"]))

        return [
            ("askai-talkai", 680, 420, true, AnyView(AskAITalkAIOverlayView(viewModel: askVM))),
            ("menubar-antijitter", 360, 560, false, AnyView(menuComposite)),
            ("settings-search", 600, 460, false, AnyView(SettingsSearchView(model: searchModel))),
            ("oklch-theme-studio", 700, 540, false, AnyView(OKLCHThemeStudioView(model: studioModel))),
            ("welcome-wizard", 640, 440, false, AnyView(WelcomeWizardView(model: wizardModel))),
        ]
    }

    private static func hasVisualVariance(_ bytes: RawSpan) -> Bool {
        guard bytes.byteCount >= 16 else { return false }
        let (r0, g0, b0) = (bytes[0], bytes[1], bytes[2])
        var distinct = 0
        var i = 0
        while i + 3 < bytes.byteCount {
            if abs(Int(bytes[i]) - Int(r0)) > 12 ||
                abs(Int(bytes[i + 1]) - Int(g0)) > 12 ||
                abs(Int(bytes[i + 2]) - Int(b0)) > 12 {
                distinct += 1
                if distinct > 200 { return true }
            }
            i += 16
        }
        return false
    }
}
