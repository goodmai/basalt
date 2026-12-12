import ArgumentParser
import BasaltCore
import Foundation
import SwiftUI
import Synchronization
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI

@Suite("Release update core, SemVer comparison, cache TTL/permissions, and changelog parsing (#1299)")
struct ReleaseUpdateCoreTests {
    static let sampleReleaseJSON = """
    {
      "tag_name": "v0.18.0",
      "name": "Basalt v0.18.0 — Adaptive Runtime & Release Auto-Check",
      "html_url": "https://github.com/goodmai/basalt/releases/tag/v0.18.0",
      "body": "## Highlights\\n- Auto-detect new Basalt releases in GUI and CLI with `--changelog`.\\n- Dismissible update banner and What's New sheet.\\n\\n```bash\\nbasalt --changelog\\n```",
      "published_at": "2026-12-12T06:00:00Z",
      "draft": false,
      "prerelease": false
    }
    """

    static let sampleChangelogMarkdown = """
    # Changelog

    ## Unreleased

    ## 0.18.0 — 2026-12-12

    ### Release Detection & Changelog
    - Auto-detect new Basalt releases across CLI and macOS GUI.
    - Added `basalt --changelog` and What's New sheet.

    ```markdown
    ## Not a section heading inside code fence
    ```

    ## [0.17.0] - 2026-12-09

    - Adaptive runtime, `.bslt` RFC-001, and Qwen4 MACaQ streaming.

    ## v0.16.0 (2026-12-07)

    - Raon-1 boost and MACaQ e-means codebooks.
    """

    @Test("ReleaseUpdateCheckCore compares SemVer, validates GitHub HTTPS host, and parses full and minimal JSON payloads")
    func parsesAndValidatesReleases() throws {
        #expect(ReleaseUpdateCheckCore.isNewer("v0.18.0", than: "0.17.0"))
        #expect(ReleaseUpdateCheckCore.isNewer("0.17.1", than: "0.17"))
        #expect(ReleaseUpdateCheckCore.isNewer("1.0.0-rc1", than: "0.99.9"))
        #expect(!ReleaseUpdateCheckCore.isNewer("v0.17.0", than: "0.17.0"))
        #expect(!ReleaseUpdateCheckCore.isNewer("0.16.9", than: "0.17.0"))
        #expect(!ReleaseUpdateCheckCore.isNewer("not-a-version", than: "0.17.0"))

        let parsed = try #require(ReleaseUpdateCheckCore.parseGitHubRelease(Data(Self.sampleReleaseJSON.utf8), current: "0.17.0"))
        #expect(parsed.version == "0.18.0")
        #expect(parsed.title == "Basalt v0.18.0 — Adaptive Runtime & Release Auto-Check")
        #expect(parsed.notes.contains("Auto-detect new Basalt releases"))
        #expect(parsed.publishedAt != nil)
        #expect(parsed.url == URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.18.0"))

        let anyCurrent = try #require(ReleaseUpdateCheckCore.parseGitHubReleaseAny(Data(Self.sampleReleaseJSON.utf8)))
        #expect(anyCurrent.version == "0.18.0")
        #expect(ReleaseUpdateCheckCore.parseGitHubRelease(Data(Self.sampleReleaseJSON.utf8), current: "0.18.0") == nil)

        for invalid in [
            Self.sampleReleaseJSON.replacingOccurrences(of: "https://github.com", with: "http://github.com"),
            Self.sampleReleaseJSON.replacingOccurrences(of: "https://github.com", with: "https://evil.example"),
            Self.sampleReleaseJSON.replacingOccurrences(of: "\"draft\": false", with: "\"draft\": true"),
            Self.sampleReleaseJSON.replacingOccurrences(of: "\"prerelease\": false", with: "\"prerelease\": true"),
        ] {
            #expect(ReleaseUpdateCheckCore.parseGitHubRelease(Data(invalid.utf8), current: "0.17.0") == nil)
        }

        let minimal = #"{"tag_name":"v0.18.1","html_url":"https://github.com/goodmai/basalt/releases/tag/v0.18.1"}"#
        let minParsed = try #require(ReleaseUpdateCheckCore.parseGitHubRelease(Data(minimal.utf8), current: "0.18.0"))
        #expect(minParsed.title.isEmpty && minParsed.notes.isEmpty && minParsed.publishedAt == nil)
        #expect(minParsed.displayTitle == "Basalt v0.18.1")
    }

    @Test("Release cache respects 24h TTL, invalidates on local upgrade, preserves valid updates when offline, and supports forced refresh")
    func cacheTTLAndOfflinePreservation() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-release-cache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cacheURL = dir.appending(path: "update-check.json")
        let release = ReleaseUpdate(
            version: "0.18.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.18.0")!,
            title: "Basalt v0.18.0",
            notes: "- New release notes"
        )
        let now = Date(timeIntervalSince1970: 1_797_000_000)
        let fetchCount = Mutex(0)

        let first = await ReleaseUpdateCheckCore.checkCached(current: "0.17.0", now: now, cacheURL: cacheURL) {
            fetchCount.withLock { $0 += 1 }
            return .update(release)
        }
        #expect(first == release && fetchCount.withLock { $0 } == 1)

        let cachedHit = await ReleaseUpdateCheckCore.checkCached(
            current: "0.17.0",
            now: now.addingTimeInterval(3600),
            cacheURL: cacheURL
        ) {
            fetchCount.withLock { $0 += 1 }
            return .upToDate
        }
        #expect(cachedHit == release && fetchCount.withLock { $0 } == 1)

        let afterUpgrade = await ReleaseUpdateCheckCore.checkCached(
            current: "0.18.0",
            now: now.addingTimeInterval(3600),
            cacheURL: cacheURL
        ) {
            fetchCount.withLock { $0 += 1 }
            return .upToDate
        }
        #expect(afterUpgrade == nil && fetchCount.withLock { $0 } == 1)

        let offlineStale = await ReleaseUpdateCheckCore.checkCached(
            current: "0.17.0",
            now: now.addingTimeInterval(90_000),
            cacheURL: cacheURL
        ) {
            fetchCount.withLock { $0 += 1 }
            return .failed
        }
        #expect(offlineStale == release && fetchCount.withLock { $0 } == 2)

        let forced = await ReleaseUpdateCheckCore.checkCached(
            current: "0.17.0",
            now: now.addingTimeInterval(90_100),
            cacheURL: cacheURL,
            force: true
        ) {
            fetchCount.withLock { $0 += 1 }
            return .upToDate
        }
        #expect(forced == nil && fetchCount.withLock { $0 } == 3)
    }

    @Test("Release cache enforces 0o600 permissions and rejects symlinks")
    func cachePermissionsAndSymlinkSafety() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-release-perm-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cacheURL = dir.appending(path: "update-check.json")
        let entry = ReleaseUpdateCacheEntry(
            checkedAt: Date(timeIntervalSince1970: 1_797_000_000),
            currentVersion: "0.17.0",
            latest: nil
        )
        ReleaseUpdateCheckCore.saveCache(entry, at: cacheURL)
        let attrs = try FileManager.default.attributesOfItem(atPath: cacheURL.path)
        #expect((attrs[.posixPermissions] as? NSNumber)?.intValue == 0o600)
        #expect(ReleaseUpdateCheckCore.loadCache(at: cacheURL) == entry)

        let symlinkURL = dir.appending(path: "symlink-cache.json")
        try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: cacheURL)
        #expect(ReleaseUpdateCheckCore.loadCache(at: symlinkURL) == nil)
    }

    @Test("ChangelogParser parses versioned headings across formats, ignores fenced code headings, and formats CLI output")
    func parsesAndFormatsChangelog() throws {
        let sections = ChangelogParser.parse(Self.sampleChangelogMarkdown)
        #expect(sections.count == 4)
        #expect(sections[0].version == "Unreleased" && sections[0].body.isEmpty)
        #expect(sections[1].version == "0.18.0" && sections[1].date == "2026-12-12")
        #expect(sections[1].body.contains("## Not a section heading inside code fence"))
        #expect(sections[2].version == "0.17.0" && sections[2].date == "2026-12-09")
        #expect(sections[3].version == "0.16.0" && sections[3].date == "2026-12-07")

        let latest = try #require(ChangelogParser.section(for: nil, in: Self.sampleChangelogMarkdown))
        #expect(latest.version == "0.18.0")

        let requested = try #require(ChangelogParser.section(for: "v0.16.0", in: Self.sampleChangelogMarkdown))
        #expect(requested.version == "0.16.0" && requested.body.contains("Raon-1"))
        #expect(ChangelogParser.section(for: "9.9.9", in: Self.sampleChangelogMarkdown) == nil)
        #expect(ChangelogParser.summary(from: Self.sampleChangelogMarkdown, limit: 2).map(\.version) == ["0.18.0", "0.17.0"])

        let release = ReleaseUpdate(
            version: "0.18.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.18.0")!,
            title: "Basalt v0.18.0",
            notes: "- Faster startup"
        )
        let plainNotice = ChangelogParser.formatCLIUpdateNotice(release, currentVersion: "0.17.0", ansi: false)
        #expect(plainNotice.contains("v0.17.0 → v0.18.0") && plainNotice.contains("basalt --changelog") && !plainNotice.contains("\u{1B}["))
        #expect(ChangelogParser.formatCLIUpdateNotice(release, currentVersion: "0.17.0", ansi: true).contains("\u{1B}[1m"))
        let embedded = ChangelogParser.embeddedSummary(for: "0.17.0")
        #expect(embedded.version == "0.17.0" && embedded.body.contains("releases"))
    }
}

@Suite("CLI update suppression policy, async notifier, and --changelog command (#1299)")
struct CLIChangelogAndNotifierTests {
    @Test("CLIUpdatePolicy enforces TTY, env, flag, and machine-output suppression and rewrites --changelog and --no-update-check")
    func cliPolicyAndArgumentParsing() throws {
        #expect(!CLIUpdatePolicy.shouldCheck(arguments: ["list"], environment: [:], isStderrTTY: false))
        #expect(CLIUpdatePolicy.shouldCheck(arguments: ["list"], environment: [:], isStderrTTY: true))
        #expect(CLIUpdatePolicy.shouldCheck(arguments: ["serve", "--rest"], environment: [:], isStderrTTY: true))

        #expect(!CLIUpdatePolicy.shouldCheck(arguments: ["list"], environment: ["BASALT_NO_UPDATE_CHECK": "1"], isStderrTTY: true))
        #expect(!CLIUpdatePolicy.shouldCheck(arguments: ["list"], environment: ["CI": "true"], isStderrTTY: true))
        #expect(!CLIUpdatePolicy.shouldCheck(arguments: ["list"], environment: ["GITHUB_ACTIONS": "true"], isStderrTTY: true))
        #expect(CLIUpdatePolicy.shouldCheck(arguments: ["list"], environment: ["BASALT_NO_UPDATE_CHECK": "0", "CI": "false"], isStderrTTY: true))

        for suppressed in [
            ["--no-update-check", "list"], ["list", "--json"], ["serve", "--mcp"],
            ["models", "inspect", "--format", "json"], ["models", "inspect", "--format=json"],
            ["--changelog"], ["changelog"], ["--version"], ["--help"], ["ring-worker"],
        ] {
            #expect(!CLIUpdatePolicy.shouldCheck(arguments: suppressed, environment: [:], isStderrTTY: true))
        }

        let stripped = CLIUpdatePolicy.preprocess(["--no-update-check", "list"])
        #expect(stripped.arguments == ["list"] && stripped.suppressUpdateCheck)

        let promptLiteral = CLIUpdatePolicy.preprocess(["chat", "-p", "--no-update-check"])
        #expect(promptLiteral.arguments == ["chat", "-p", "--no-update-check"] && !promptLiteral.suppressUpdateCheck)

        let rewritten = CLIUpdatePolicy.preprocess(["--changelog", "--changelog-version", "0.16.0", "--raw"])
        #expect(rewritten.arguments == ["changelog", "--version", "0.16.0", "--raw"] && rewritten.suppressUpdateCheck)

        let chatCmd = try #require(try BasaltCLI.parseAsRoot(["--changelog"]) as? ChatCommand)
        #expect(chatCmd.changelog)

        let changelogCmd = try #require(try BasaltCLI.parseAsRoot(["changelog", "--version", "0.16.0", "--raw"]) as? ChangelogCommand)
        #expect(changelogCmd.version == "0.16.0" && changelogCmd.raw)
    }

    @Test("CLIUpdateNotifier emits notice on fresh cache hit, fetches asynchronously on miss, and stays silent offline")
    func cliNotifierLifecycle() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-cli-notify-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cacheURL = dir.appending(path: "update-check.json")
        let now = Date(timeIntervalSince1970: 1_797_100_000)
        let release = ReleaseUpdate(
            version: "0.18.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.18.0")!,
            notes: "- New feature"
        )

        let outputMiss = Mutex<[String]>([])
        let missConfig = CLIUpdateNotifier.Config(
            arguments: ["list"], environment: [:], isStderrTTY: true,
            currentVersion: "0.17.0", now: now, cacheURL: cacheURL
        )
        let missSession = CLIUpdateNotifier.startIfEligible(
            missConfig,
            writeStderr: { text in outputMiss.withLock { $0.append(text) } },
            fetch: { .update(release) }
        )
        #expect(!missSession.alreadyNotified)
        await CLIUpdateNotifier.finish(
            missSession, currentVersion: "0.17.0", ansi: false, grace: nil,
            writeStderr: { text in outputMiss.withLock { $0.append(text) } }
        )
        #expect(outputMiss.withLock { $0.joined() }.contains("v0.17.0 → v0.18.0"))

        let outputHit = Mutex<[String]>([])
        let hitSession = CLIUpdateNotifier.startIfEligible(
            missConfig,
            writeStderr: { text in outputHit.withLock { $0.append(text) } },
            fetch: { .failed }
        )
        #expect(hitSession.alreadyNotified && outputHit.withLock { $0.joined() }.contains("v0.17.0 → v0.18.0"))

        let outputOffline = Mutex<[String]>([])
        let offlineConfig = CLIUpdateNotifier.Config(
            arguments: ["list"], environment: [:], isStderrTTY: true,
            currentVersion: "0.17.0", now: now, cacheURL: dir.appending(path: "offline.json")
        )
        let offlineSession = CLIUpdateNotifier.startIfEligible(
            offlineConfig,
            writeStderr: { text in outputOffline.withLock { $0.append(text) } },
            fetch: { .failed }
        )
        await CLIUpdateNotifier.finish(
            offlineSession, currentVersion: "0.17.0", ansi: false, grace: nil,
            writeStderr: { text in outputOffline.withLock { $0.append(text) } }
        )
        #expect(outputOffline.withLock { $0.isEmpty })
    }

    @Test("ChangelogCommand resolves local CHANGELOG.md sections, --all summary, and unknown version errors")
    func changelogCommandLocalAndErrors() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-changelog-local-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let changelogURL = dir.appending(path: "CHANGELOG.md")
        try ReleaseUpdateCoreTests.sampleChangelogMarkdown.write(to: changelogURL, atomically: true, encoding: .utf8)

        var req = ChangelogRequest(raw: true)
        req.currentVersion = "0.17.0"
        req.cacheURL = dir.appending(path: "update-check.json")
        req.changelogURL = changelogURL
        req.colorize = false

        let latestLocal = try await ChangelogCommand.resolveOutput(req)
        #expect(latestLocal.contains("Basalt v0.18.0 — 2026-12-12") && latestLocal.contains("Auto-detect new Basalt releases"))

        var reqSpecific = req
        reqSpecific.version = "0.16.0"
        let specificLocal = try await ChangelogCommand.resolveOutput(reqSpecific)
        #expect(specificLocal.contains("Basalt v0.16.0") && specificLocal.contains("Raon-1"))

        var reqAll = req
        reqAll.all = true
        let allLocal = try await ChangelogCommand.resolveOutput(reqAll)
        #expect(allLocal.contains("0.18.0") && allLocal.contains("0.17.0") && allLocal.contains("0.16.0"))

        var reqMissing = req
        reqMissing.version = "9.9.9"
        await #expect(throws: ValidationError.self) { _ = try await ChangelogCommand.resolveOutput(reqMissing) }
    }

    @Test("ChangelogCommand resolves cached newer releases, remote GitHub fetches, and embedded fallback")
    func changelogCommandCacheRemoteAndFallback() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-changelog-remote-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cacheURL = dir.appending(path: "update-check.json")

        let cachedRelease = ReleaseUpdate(
            version: "0.19.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.19.0")!,
            title: "Basalt v0.19.0",
            notes: "- Cached upcoming release notes"
        )
        ReleaseUpdateCheckCore.saveCache(
            ReleaseUpdateCacheEntry(checkedAt: Date(), currentVersion: "0.17.0", latest: cachedRelease),
            at: cacheURL
        )
        var req = ChangelogRequest(raw: true)
        req.currentVersion = "0.17.0"
        req.cacheURL = cacheURL
        req.changelogURL = nil
        req.colorize = false

        let fromCache = try await ChangelogCommand.resolveOutput(req)
        #expect(fromCache.contains("Installed: v0.17.0 → Available: v0.19.0") && fromCache.contains("Cached upcoming release notes"))

        var reqRemote = req
        reqRemote.remote = true
        let remoteRelease = ReleaseUpdate(
            version: "0.20.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.20.0")!,
            title: "Basalt v0.20.0",
            notes: "- Fresh GitHub release body"
        )
        let fromRemote = try await ChangelogCommand.resolveOutput(reqRemote) { remoteRelease }
        #expect(fromRemote.contains("Basalt v0.20.0") && fromRemote.contains("Fresh GitHub release body"))

        var reqFallback = ChangelogRequest(raw: true)
        reqFallback.currentVersion = "0.17.0"
        reqFallback.cacheURL = dir.appending(path: "missing-cache.json")
        reqFallback.changelogURL = nil
        reqFallback.colorize = false
        let fallbackText = try await ChangelogCommand.resolveOutput(reqFallback)
        #expect(fallbackText.contains("Basalt v0.17.0") && fallbackText.contains("releases"))
    }
}

@Suite("macOS app update dismissal, one-time notifications, and Light/Dark visual rendering (#1299)")
struct MacReleaseUpdateUITests {
    @MainActor
    @Test("AppModel persists dismissed version, fires one-time notification per version, and supports manual forced checks")
    func appModelUpdateDismissalAndOneTimeNotification() async throws {
        let suite = "basalt-update-1299-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        let model = try AppModel(
            launch: HelperLaunch(executable: URL(fileURLWithPath: "/usr/bin/false"), arguments: []),
            model: "org/model",
            storeURL: nil,
            drafts: DraftStore(load: { _ in "" }, save: { _, _ in })
        )
        var notifiedVersions: [String] = []
        model.updateFound = { notifiedVersions.append($0.version) }

        let v18 = AvailableUpdate(
            version: "0.18.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.18.0")!,
            title: "Basalt v0.18.0",
            notes: "- Auto-detect releases"
        )
        let v19 = AvailableUpdate(
            version: "0.19.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.19.0")!,
            title: "Basalt v0.19.0",
            notes: "- Next release"
        )
        let now = Date(timeIntervalSince1970: 1_797_200_000)

        await model.checkForUpdate(defaults: defaults, now: now) { v18 }
        #expect(model.update == v18 && model.visibleUpdate == v18 && model.lastUpdateCheck == now && notifiedVersions == ["0.18.0"])

        model.dismissUpdate(defaults: defaults)
        #expect(model.visibleUpdate == nil && model.update == v18)
        #expect(defaults.string(forKey: UpdateCheck.dismissedVersionKey) == "0.18.0")

        defaults.set(false, forKey: UpdateCheck.enabledKey)
        await model.checkForUpdate(defaults: defaults, now: now.addingTimeInterval(60), force: true) { v18 }
        #expect(model.visibleUpdate == nil && notifiedVersions == ["0.18.0"])

        await model.checkForUpdate(defaults: defaults, now: now.addingTimeInterval(120), force: true) { v19 }
        #expect(model.visibleUpdate == v19 && notifiedVersions == ["0.18.0", "0.19.0"])
    }

    private static func sampleVisualUpdate() -> AvailableUpdate {
        let sampleNotes = """
        ### Highlights
        - **Release auto-detection** across both the macOS app and `basalt` CLI (`--changelog`, `--no-update-check`).
        - **Dismissible Update Banner & What's New Sheet** with formatted Markdown release notes and one-time macOS notifications.
        - **24-hour offline-safe cache** stored at `~/.cache/basalt/update-check.json` with `0o600` permissions.

        ### CLI Quick Start
        ```bash
        basalt --changelog
        basalt --changelog --changelog-version 0.17.0
        ```
        """
        return AvailableUpdate(
            version: "0.18.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.18.0")!,
            title: "Basalt v0.18.0 — Release Auto-Detection & Changelog",
            notes: sampleNotes,
            publishedAt: Date(timeIntervalSince1970: 1_797_055_200)
        )
    }

    @MainActor
    @Test("Renders UpdateBannerView in RootView, ReleaseNotesSheet, MenuBarContent, and SettingsView across Light and Dark modes")
    func rendersUpdateBannerAndWhatsNewSheetScreenshots() async throws {
        let model = try await VisualSceneFixtures.makeAppModel(phase: .ready(port: 58_200), withSummaries: true)
        let update = Self.sampleVisualUpdate()
        model.updateNotice = UpdateNoticeState(
            available: update,
            lastChecked: update.publishedAt,
            checkStatus: .updateAvailable(update.version)
        )

        let bannerSpec = VisualSceneSpec(id: VisualSceneID("update.banner"), width: 1080, height: 680)
        let bannerLight = try OffscreenSceneRenderer.render(RootView(model: model), spec: bannerSpec, variant: .lightStandard)
        let bannerDark = try OffscreenSceneRenderer.render(RootView(model: model), spec: bannerSpec, variant: .darkStandard)
        #expect(bannerLight.width == 2160 && bannerLight.height == 1360 && !bannerLight.png.isEmpty)
        #expect(bannerDark.width == 2160 && bannerDark.height == 1360 && !bannerDark.png.isEmpty)

        let sheetView = ReleaseNotesSheet(update: update, currentVersion: "0.17.0") {}
        let sheetSpec = VisualSceneSpec(id: VisualSceneID("update.whats_new"), width: 620, height: 540)
        let sheetLight = try OffscreenSceneRenderer.render(sheetView, spec: sheetSpec, variant: .lightStandard)
        let sheetDark = try OffscreenSceneRenderer.render(sheetView, spec: sheetSpec, variant: .darkStandard)
        #expect(sheetLight.width == 1240 && sheetLight.height == 1080 && !sheetLight.png.isEmpty)
        #expect(sheetDark.width == 1240 && sheetDark.height == 1080 && !sheetDark.png.isEmpty)

        let menuSpec = VisualSceneSpec(id: .menuBarPopover, width: 320, height: 420)
        let menuBitmap = try OffscreenSceneRenderer.render(MenuBarContent(model: model) {}, spec: menuSpec, variant: .darkStandard)
        #expect(menuBitmap.width > 0 && !menuBitmap.png.isEmpty)

        let settingsSpec = VisualSceneSpec(id: .settingsTabs, width: 520, height: 440)
        let settingsBitmap = try OffscreenSceneRenderer.render(
            SettingsView(keychain: .memory(), model: model),
            spec: settingsSpec,
            variant: .lightStandard
        )
        #expect(settingsBitmap.width > 0 && !settingsBitmap.png.isEmpty)

        if let exportPath = ProcessInfo.processInfo.environment["BASALT_RELEASE_SCREENSHOT_DIR"], !exportPath.isEmpty {
            let outDir = URL(fileURLWithPath: exportPath)
            try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
            try bannerLight.png.write(to: outDir.appending(path: "v018_update_banner_light.png"), options: .atomic)
            try bannerDark.png.write(to: outDir.appending(path: "v018_update_banner_dark.png"), options: .atomic)
            try sheetLight.png.write(to: outDir.appending(path: "v018_whats_new_sheet_light.png"), options: .atomic)
            try sheetDark.png.write(to: outDir.appending(path: "v018_whats_new_sheet_dark.png"), options: .atomic)
        }
    }
}
