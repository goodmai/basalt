import ArgumentParser
import BasaltCore
import CryptoKit
import Foundation
import SwiftUI
import Synchronization
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI

@Suite("ReleaseUpdate assets, SelfUpdateCore manifest, path validation, and install kind (#1457)")
struct SelfUpdateCoreTests {
    static let sampleReleaseWithAssetsJSON = """
    {
      "tag_name": "v0.22.0",
      "name": "Basalt v0.22.0",
      "html_url": "https://github.com/goodmai/basalt/releases/tag/v0.22.0",
      "body": "- Background self-update",
      "published_at": "2026-12-16T10:00:00Z",
      "draft": false,
      "prerelease": false,
      "assets": [
        {
          "name": "basalt-v0.22.0-macos-arm64.tar.gz",
          "browser_download_url": "https://github.com/goodmai/basalt/releases/download/v0.22.0/basalt-v0.22.0-macos-arm64.tar.gz",
          "size": 1024,
          "digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        },
        {
          "name": "basalt-sha256.txt",
          "browser_download_url": "https://objects.githubusercontent.com/github-production-release-asset-1/basalt-sha256.txt",
          "size": 256
        },
        {
          "name": "Basalt-0.22.0.zip",
          "browser_download_url": "https://release-assets.githubusercontent.com/github-production-release-asset-2/Basalt-0.22.0.zip",
          "size": 4096,
          "digest": "sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
        },
        {
          "name": "evil.tar.gz",
          "browser_download_url": "https://evil.example/evil.tar.gz",
          "size": 99
        },
        {
          "name": "http.tar.gz",
          "browser_download_url": "http://github.com/goodmai/basalt/releases/download/v0.22.0/http.tar.gz",
          "size": 99
        }
      ]
    }
    """

    @Test("ReleaseUpdate parses trusted GitHub asset URLs, rejects untrusted hosts, and decodes legacy cache entries")
    func parsesReleaseAssetsAndEnforcesTrustedHosts() throws {
        let release = try #require(
            ReleaseUpdateCheckCore.parseGitHubRelease(Data(Self.sampleReleaseWithAssetsJSON.utf8), current: "0.21.0")
        )
        #expect(release.assets.count == 3)
        #expect(SelfUpdateCore.selectCLIAsset(in: release)?.name == "basalt-v0.22.0-macos-arm64.tar.gz")
        #expect(SelfUpdateCore.selectAppAsset(in: release)?.name == "Basalt-0.22.0.zip")
        #expect(SelfUpdateCore.selectChecksumManifestAsset(in: release)?.name == "basalt-sha256.txt")

        let legacyJSON = """
        {
          "checkedAt": "2026-12-16T00:00:00Z",
          "currentVersion": "0.20.0",
          "latest": {
            "version": "0.21.0",
            "url": "https://github.com/goodmai/basalt/releases/tag/v0.21.0",
            "title": "Basalt v0.21.0",
            "notes": "- Notes"
          }
        }
        """
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(ReleaseUpdateCacheEntry.self, from: Data(legacyJSON.utf8))
        #expect(decoded.latest?.version == "0.21.0" && decoded.latest?.assets.isEmpty == true)
    }

    @Test("SelfUpdateCore detects development, homebrew, appBundle, and standaloneCLI install kinds")
    func detectsInstallKinds() throws {
        let devBuild = SelfUpdateCore.detectInstallKind(
            executableURL: URL(fileURLWithPath: "/Users/dev/mlx/.build/arm64-apple-macosx/release/Basalt"),
            resolveSymlinks: false
        )
        #expect(devBuild == .developmentBuild(URL(fileURLWithPath: "/Users/dev/mlx/.build/arm64-apple-macosx/release/Basalt")))

        let derivedData = SelfUpdateCore.detectInstallKind(
            executableURL: URL(fileURLWithPath: "/Users/dev/Library/Developer/Xcode/DerivedData/Basalt/Build/Products/Release/Basalt.app/Contents/MacOS/Basalt"),
            bundleURL: URL(fileURLWithPath: "/Users/dev/Library/Developer/Xcode/DerivedData/Basalt/Build/Products/Release/Basalt.app"),
            resolveSymlinks: false
        )
        guard case .developmentBuild = derivedData else {
            Issue.record("Expected developmentBuild for DerivedData")
            return
        }

        let brew = SelfUpdateCore.detectInstallKind(
            executableURL: URL(fileURLWithPath: "/opt/homebrew/Cellar/basalt/0.21.0/libexec/basalt"),
            resolveSymlinks: false
        )
        #expect(brew == .homebrew(formula: "goodmai/basalt/basalt"))

        let appExec = SelfUpdateCore.detectInstallKind(
            executableURL: URL(fileURLWithPath: "/Applications/Basalt.app/Contents/MacOS/Basalt"),
            bundleURL: URL(fileURLWithPath: "/Applications/Basalt.app"),
            resolveSymlinks: false
        )
        #expect(appExec == .appBundle(URL(fileURLWithPath: "/Applications/Basalt.app")))

        let appHelper = SelfUpdateCore.detectInstallKind(
            executableURL: URL(fileURLWithPath: "/Applications/Basalt.app/Contents/Helpers/basalt"),
            resolveSymlinks: false
        )
        if case .appBundle(let helperAppURL) = appHelper {
            #expect(helperAppURL.path == "/Applications/Basalt.app")
        } else {
            Issue.record("Expected appBundle for helper inside .app")
        }

        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-kind-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let realDir = dir.appending(path: "basalt-macos-arm64")
        let binDir = dir.appending(path: "bin")
        try FileManager.default.createDirectory(at: realDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: binDir, withIntermediateDirectories: true)
        let realBin = realDir.appending(path: "basalt")
        try Data("#!/bin/sh\n".utf8).write(to: realBin)
        let symlinkBin = binDir.appending(path: "basalt")
        try FileManager.default.createSymbolicLink(at: symlinkBin, withDestinationURL: realBin)

        let detected = SelfUpdateCore.detectInstallKind(executableURL: symlinkBin)
        #expect(detected == .standaloneCLI(
            directory: realDir.resolvingSymlinksInPath().standardizedFileURL,
            binary: realBin.resolvingSymlinksInPath().standardizedFileURL
        ))
    }

    @Test("SelfUpdateCore parses SHA-256 digests/manifests and rejects unsafe archive entries or escaping symlinks")
    func parsesChecksumsAndValidatesArchiveEntries() throws {
        let hexA = String(repeating: "a", count: 64)
        let hexB = String(repeating: "b", count: 64)
        #expect(SelfUpdateCore.parseDigest("sha256:\(hexA.uppercased())") == hexA)
        #expect(SelfUpdateCore.parseDigest("md5:\(hexA)") == nil)
        #expect(SelfUpdateCore.parseDigest("sha256:short") == nil)

        let manifest = """
        \(hexA)  ./basalt-v0.22.0-macos-arm64.tar.gz
        \(hexB) *Basalt-0.22.0.zip
        invalid-line
        """
        let parsed = SelfUpdateCore.parseChecksumManifest(manifest)
        #expect(parsed["basalt-v0.22.0-macos-arm64.tar.gz"] == hexA)
        #expect(parsed["Basalt-0.22.0.zip"] == hexB)

        let matchingAsset = ReleaseAsset(
            name: "basalt-v0.22.0-macos-arm64.tar.gz",
            downloadURL: URL(string: "https://github.com/goodmai/basalt/releases/download/v0.22.0/basalt-v0.22.0-macos-arm64.tar.gz")!,
            size: 100,
            digest: "sha256:\(hexA)"
        )
        #expect(SelfUpdateCore.resolveExpectedSHA256(for: matchingAsset, manifestText: manifest) == hexA)

        let conflictingAsset = ReleaseAsset(
            name: "basalt-v0.22.0-macos-arm64.tar.gz",
            downloadURL: matchingAsset.downloadURL,
            size: 100,
            digest: "sha256:\(hexB)"
        )
        #expect(SelfUpdateCore.resolveExpectedSHA256(for: conflictingAsset, manifestText: manifest) == nil)

        #expect(SelfUpdateCore.validateArchiveEntryPath("basalt-macos-arm64/basalt"))
        #expect(!SelfUpdateCore.validateArchiveEntryPath("../evil"))
        #expect(!SelfUpdateCore.validateArchiveEntryPath("basalt/../../etc/passwd"))
        #expect(!SelfUpdateCore.validateArchiveEntryPath("/etc/passwd"))
        #expect(!SelfUpdateCore.validateArchiveEntryPath("bad\0name"))

        #expect(SelfUpdateCore.validateArchiveSymlink(entryPath: "Basalt.app/Contents/Frameworks/Foo.framework/Current", linkTarget: "Versions/A"))
        #expect(!SelfUpdateCore.validateArchiveSymlink(entryPath: "Basalt.app/Contents/evil", linkTarget: "../../../etc/passwd"))
        #expect(!SelfUpdateCore.validateArchiveSymlink(entryPath: "Basalt.app/Contents/evil", linkTarget: "/etc/passwd"))

        let badTar = "lrwxr-xr-x 0 user group 0 Dec 16 12:00 basalt-macos-arm64/evil -> ../../../etc/passwd\n"
        #expect(throws: SelfUpdateError.self) {
            try SelfUpdateCore.validateTarListing(badTar)
        }
    }

    @Test("SelfUpdateCore state enforces 0o600 permissions, symlink safety, and bounded failure backoff")
    func statePermissionsAndBackoff() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-state-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let stateURL = dir.appending(path: "update-state.json")
        let now = Date(timeIntervalSince1970: 1_797_300_000)

        #expect(SelfUpdateCore.shouldAttemptAutoUpdate(state: nil, targetVersion: "0.22.0", currentVersion: "0.21.0", now: now))

        let failed1 = SelfUpdateCore.recordFailure(state: nil, version: "0.22.0", error: "network", now: now)
        SelfUpdateCore.saveState(failed1, at: stateURL)
        let attrs = try FileManager.default.attributesOfItem(atPath: stateURL.path)
        #expect((attrs[.posixPermissions] as? NSNumber)?.intValue == 0o600)
        #expect(SelfUpdateCore.loadState(at: stateURL) == failed1)

        #expect(!SelfUpdateCore.shouldAttemptAutoUpdate(state: failed1, targetVersion: "0.22.0", currentVersion: "0.21.0", now: now.addingTimeInterval(60)))
        #expect(SelfUpdateCore.shouldAttemptAutoUpdate(state: failed1, targetVersion: "0.22.0", currentVersion: "0.21.0", now: now.addingTimeInterval(901)))
        #expect(SelfUpdateCore.shouldAttemptAutoUpdate(state: failed1, targetVersion: "0.22.1", currentVersion: "0.21.0", now: now.addingTimeInterval(5)))

        let succeeded = SelfUpdateCore.recordSuccess(state: failed1, version: "0.22.0", now: now)
        #expect(!SelfUpdateCore.shouldAttemptAutoUpdate(state: succeeded, targetVersion: "0.22.0", currentVersion: "0.21.0", now: now.addingTimeInterval(100_000)))

        let symURL = dir.appending(path: "symlink-state.json")
        try FileManager.default.createSymbolicLink(at: symURL, withDestinationURL: stateURL)
        #expect(SelfUpdateCore.loadState(at: symURL) == nil)
    }
}

@Suite("SelfUpdateInstaller lock, download verification, smoke check, and atomic swap (#1457)")
struct SelfUpdateInstallerTests {
    @Test("SelfUpdateLock enforces single-flight exclusion and cleans up stale dead-PID locks")
    func lockSingleFlightAndStaleCleanup() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-lock-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let lockURL = dir.appending(path: "auto-update.lock")

        let held = try SelfUpdateLock.acquire(at: lockURL)
        #expect(throws: SelfUpdateError.lockBusy) {
            _ = try SelfUpdateLock.acquire(at: lockURL)
        }
        held.release()
        #expect(!FileManager.default.fileExists(atPath: lockURL.path))

        try FileManager.default.createDirectory(at: lockURL, withIntermediateDirectories: true)
        try Data("999999\n".utf8).write(to: lockURL.appending(path: "owner"))
        let reclaimed = try SelfUpdateLock.acquire(at: lockURL)
        reclaimed.release()
    }

    @Test("SelfUpdateInstaller verifies SHA-256, archive paths, smoke check, and atomically swaps standalone CLI")
    func installsStandaloneCLIAndRejectsTamperedOrFailingArchives() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "basalt-cli-inst-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let installDir = root.appending(path: "install")
        let cacheDir = root.appending(path: "cache")
        let payloadSrc = root.appending(path: "src/basalt-macos-arm64")
        let archivesDir = root.appending(path: "archives")
        try FileManager.default.createDirectory(at: installDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: payloadSrc.appending(path: "Basalt_BasaltCore.bundle"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: archivesDir, withIntermediateDirectories: true)

        let oldBinary = installDir.appending(path: "basalt")
        let unrelated = installDir.appending(path: "keep-me")
        try Data("#!/bin/sh\necho 0.21.0\n".utf8).write(to: oldBinary)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: oldBinary.path)
        try Data("user-file".utf8).write(to: unrelated)

        let newScript = payloadSrc.appending(path: "basalt")
        try Data("#!/bin/sh\necho 0.22.0\n".utf8).write(to: newScript)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: newScript.path)
        try Data("metallib-v22".utf8).write(to: payloadSrc.appending(path: "mlx.metallib"))
        try Data("bundle".utf8).write(to: payloadSrc.appending(path: "Basalt_BasaltCore.bundle/marker"))

        let goodTar = archivesDir.appending(path: "basalt-v0.22.0-macos-arm64.tar.gz")
        let tarProc = Process()
        tarProc.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        tarProc.arguments = ["-czf", goodTar.path, "-C", payloadSrc.deletingLastPathComponent().path, "basalt-macos-arm64"]
        try tarProc.run()
        tarProc.waitUntilExit()
        #expect(tarProc.terminationStatus == 0)

        let goodSHA = try SelfUpdateCore.sha256Hex(ofFileAt: goodTar)
        let badSHA = String(repeating: "0", count: 64)
        let env = SelfUpdateEnvironment(
            paths: SelfUpdatePaths(
                stateURL: cacheDir.appending(path: "update-state.json"),
                lockURL: cacheDir.appending(path: "auto-update.lock"),
                stagingRootURL: cacheDir.appending(path: "staging")
            ),
            downloadClient: .live(allowLocalFileURLs: true),
            now: { Date(timeIntervalSince1970: 1_797_400_000) }
        )

        let badHashRelease = ReleaseUpdate(
            version: "0.22.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.22.0")!,
            assets: [ReleaseAsset(name: "basalt-v0.22.0-macos-arm64.tar.gz", downloadURL: goodTar, size: 4096, digest: "sha256:\(badSHA)")]
        )
        await #expect(throws: SelfUpdateError.checksumMismatch(expected: badSHA, actual: goodSHA)) {
            _ = try await SelfUpdateInstaller.installCLI(
                release: badHashRelease,
                currentVersion: "0.21.0",
                directory: installDir,
                binary: oldBinary,
                environment: env,
                ignoreBackoff: true
            )
        }
        #expect((try? String(contentsOf: oldBinary, encoding: .utf8))?.contains("0.21.0") == true)

        let failingSmokeEnv = SelfUpdateEnvironment(
            paths: SelfUpdatePaths(
                stateURL: cacheDir.appending(path: "update-state-smoke.json"),
                lockURL: cacheDir.appending(path: "auto-update.lock"),
                stagingRootURL: cacheDir.appending(path: "staging")
            ),
            downloadClient: .live(allowLocalFileURLs: true),
            verifyCLISmoke: { _ in throw SelfUpdateError.verificationFailed("smoke boom") },
            now: { Date(timeIntervalSince1970: 1_797_400_000) }
        )
        let goodRelease = ReleaseUpdate(
            version: "0.22.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.22.0")!,
            assets: [ReleaseAsset(name: "basalt-v0.22.0-macos-arm64.tar.gz", downloadURL: goodTar, size: 4096, digest: "sha256:\(goodSHA)")]
        )
        await #expect(throws: SelfUpdateError.verificationFailed("smoke boom")) {
            _ = try await SelfUpdateInstaller.installCLI(
                release: goodRelease,
                currentVersion: "0.21.0",
                directory: installDir,
                binary: oldBinary,
                environment: failingSmokeEnv,
                ignoreBackoff: true
            )
        }
        #expect((try? String(contentsOf: oldBinary, encoding: .utf8))?.contains("0.21.0") == true)

        let result = try await SelfUpdateInstaller.installCLI(
            release: goodRelease,
            currentVersion: "0.21.0",
            directory: installDir,
            binary: oldBinary,
            environment: env,
            ignoreBackoff: true
        )
        #expect(result == .updated(from: "0.21.0", to: "0.22.0"))
        #expect((try String(contentsOf: oldBinary, encoding: .utf8)).contains("0.22.0"))
        #expect((try String(contentsOf: unrelated, encoding: .utf8)) == "user-file")
        #expect(FileManager.default.fileExists(atPath: installDir.appending(path: "mlx.metallib").path))
        #expect(!FileManager.default.fileExists(atPath: installDir.appending(path: "basalt.prev").path))
    }

    @Test("SelfUpdateInstaller stages signed Basalt.app zip and atomically swaps app bundle")
    func stagesAndInstallsAppBundle() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "basalt-app-inst-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let cacheDir = root.appending(path: "cache")
        let appsDir = root.appending(path: "Applications")
        let currentApp = appsDir.appending(path: "Basalt.app")
        try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        try Self.makeMinimalAppBundle(at: currentApp, version: "0.21.0")
        let (zipURL, zipSHA) = try Self.makeSignedAppZip(in: root, version: "0.22.0")

        let release = ReleaseUpdate(
            version: "0.22.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.22.0")!,
            assets: [ReleaseAsset(name: "Basalt-0.22.0.zip", downloadURL: zipURL, size: 8192, digest: "sha256:\(zipSHA)")]
        )
        let stateURL = cacheDir.appending(path: "update-state.json")
        let env = SelfUpdateEnvironment(
            paths: SelfUpdatePaths(
                stateURL: stateURL,
                lockURL: cacheDir.appending(path: "auto-update.lock"),
                stagingRootURL: cacheDir.appending(path: "staging")
            ),
            downloadClient: .live(allowLocalFileURLs: true),
            now: { Date(timeIntervalSince1970: 1_797_400_000) }
        )

        let progressEvents = Mutex<[Double]>([])
        let staged = try await SelfUpdateInstaller.stageApp(
            release: release,
            currentVersion: "0.21.0",
            targetAppURL: currentApp,
            environment: env
        ) { value in
            progressEvents.withLock { $0.append(value) }
        }
        guard case .stagedApp(let version, let stagedPath) = staged else {
            Issue.record("Expected .stagedApp result")
            return
        }
        #expect(version == "0.22.0" && FileManager.default.fileExists(atPath: stagedPath.path))
        #expect(!progressEvents.withLock { $0.isEmpty })

        try SelfUpdateInstaller.installStagedApp(stagedAppURL: stagedPath, targetAppURL: currentApp, stateURL: stateURL)
        let swappedPlistData = try Data(contentsOf: currentApp.appending(path: "Contents/Info.plist"))
        let swappedPlist = try #require(PropertyListSerialization.propertyList(from: swappedPlistData, format: nil) as? [String: Any])
        #expect((swappedPlist["CFBundleShortVersionString"] as? String) == "0.22.0")
        #expect(!FileManager.default.fileExists(atPath: appsDir.appending(path: "Basalt.app.prev").path))
        #expect(SelfUpdateCore.loadState(at: stateURL)?.lastInstalledVersion == "0.22.0")
    }
}

extension SelfUpdateInstallerTests {
    private static func makeSignedAppZip(in root: URL, version: String) throws -> (zipURL: URL, sha256: String) {
        let sourceApp = root.appending(path: "src/Basalt.app")
        try makeMinimalAppBundle(at: sourceApp, version: version)
        try runChecked("/usr/bin/codesign", ["--force", "--sign", "-", sourceApp.appending(path: "Contents/Helpers/basalt").path])
        try runChecked("/usr/bin/codesign", ["--force", "--sign", "-", sourceApp.path])
        let zipURL = root.appending(path: "Basalt-\(version).zip")
        try runChecked("/usr/bin/ditto", ["-c", "-k", "--keepParent", sourceApp.path, zipURL.path])
        let sha = try SelfUpdateCore.sha256Hex(ofFileAt: zipURL)
        return (zipURL, sha)
    }

    private static func runChecked(_ executable: String, _ arguments: [String]) throws {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        try proc.run()
        proc.waitUntilExit()
        #expect(proc.terminationStatus == 0)
    }

    private static func makeMinimalAppBundle(at appURL: URL, version: String) throws {
        let fm = FileManager.default
        let macos = appURL.appending(path: "Contents/MacOS")
        let helpers = appURL.appending(path: "Contents/Helpers")
        try fm.createDirectory(at: macos, withIntermediateDirectories: true)
        try fm.createDirectory(at: helpers, withIntermediateDirectories: true)
        let mainBin = macos.appending(path: "Basalt")
        let helperBin = helpers.appending(path: "basalt")
        try fm.copyItem(at: URL(fileURLWithPath: "/usr/bin/true"), to: mainBin)
        try fm.copyItem(at: URL(fileURLWithPath: "/usr/bin/true"), to: helperBin)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: mainBin.path)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: helperBin.path)
        let plist: [String: Any] = [
            "CFBundleIdentifier": "app.basalt.mac",
            "CFBundleName": "Basalt",
            "CFBundleExecutable": "Basalt",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": version,
            "CFBundleVersion": version,
        ]
        let plistData = try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0)
        try plistData.write(to: appURL.appending(path: "Contents/Info.plist"))
    }
}

@Suite("CLIUpdate background auto-update and UpdateCommand (#1457)")
struct CLIAutoUpdateAndCommandTests {
    @Test("CLIUpdatePolicy preprocesses --no-auto-update and gates background install by installKind and opt-outs")
    func cliAutoUpdatePolicy() throws {
        let stripped = CLIUpdatePolicy.preprocess(["--no-auto-update", "list"])
        #expect(stripped.arguments == ["list"] && stripped.suppressAutoUpdate && !stripped.suppressUpdateCheck)

        let promptLiteral = CLIUpdatePolicy.preprocess(["chat", "-p", "--no-auto-update"])
        #expect(promptLiteral.arguments == ["chat", "-p", "--no-auto-update"] && !promptLiteral.suppressAutoUpdate)

        let standalone = BasaltInstallKind.standaloneCLI(
            directory: URL(fileURLWithPath: "/usr/local/bin"),
            binary: URL(fileURLWithPath: "/usr/local/bin/basalt")
        )
        #expect(CLIUpdatePolicy.shouldAutoUpdate(arguments: ["list"], environment: [:], isStderrTTY: true, installKind: standalone))
        #expect(!CLIUpdatePolicy.shouldAutoUpdate(arguments: ["update"], environment: [:], isStderrTTY: true, installKind: standalone))
        #expect(!CLIUpdatePolicy.shouldAutoUpdate(arguments: ["--no-auto-update", "list"], environment: [:], isStderrTTY: true, installKind: standalone))
        #expect(!CLIUpdatePolicy.shouldAutoUpdate(arguments: ["list"], environment: ["BASALT_NO_AUTO_UPDATE": "1"], isStderrTTY: true, installKind: standalone))
        #expect(!CLIUpdatePolicy.shouldAutoUpdate(arguments: ["list"], environment: ["BASALT_NO_UPDATE_CHECK": "1"], isStderrTTY: true, installKind: standalone))
        #expect(!CLIUpdatePolicy.shouldAutoUpdate(arguments: ["list"], environment: ["CI": "1"], isStderrTTY: true, installKind: standalone))
        #expect(!CLIUpdatePolicy.shouldAutoUpdate(arguments: ["list"], environment: [:], isStderrTTY: false, installKind: standalone))
        #expect(!CLIUpdatePolicy.shouldAutoUpdate(arguments: ["list"], environment: [:], isStderrTTY: true, installKind: .developmentBuild(URL(fileURLWithPath: "/tmp/.build/Basalt"))))
        #expect(!CLIUpdatePolicy.shouldAutoUpdate(arguments: ["list"], environment: [:], isStderrTTY: true, installKind: .homebrew(formula: "goodmai/basalt/basalt")))
    }

    @Test("CLIUpdateNotifier runs background auto-update for standalone CLI")
    func cliNotifierAutoUpdateSuccess() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-cli-auto-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let release = Self.sampleCLIRelease()
        var config = CLIUpdateNotifier.Config(
            arguments: ["list"],
            environment: [:],
            isStderrTTY: true,
            currentVersion: "0.21.0",
            now: Date(timeIntervalSince1970: 1_797_500_000),
            cacheURL: dir.appending(path: "cache-updated.json")
        )
        config.installKind = .standaloneCLI(directory: dir.appending(path: "bin"), binary: dir.appending(path: "bin/basalt"))
        config.stateURL = dir.appending(path: "state-updated.json")
        let output = Mutex<[String]>([])
        let session = CLIUpdateNotifier.startIfEligible(
            config,
            writeStderr: { text in output.withLock { $0.append(text) } },
            fetch: { .update(release) },
            autoUpdate: { _ in .updated(from: "0.21.0", to: "0.22.0") }
        )
        await CLIUpdateNotifier.finish(
            session,
            currentVersion: "0.21.0",
            ansi: false,
            grace: nil,
            writeStderr: { text in output.withLock { $0.append(text) } }
        )
        #expect(output.withLock { $0.joined() }.contains("Updated Basalt v0.21.0 → v0.22.0 (active on next launch)"))
    }

    @Test("CLIUpdateNotifier falls back to passive notice when background auto-update skips")
    func cliNotifierAutoUpdateFallback() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-cli-fb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let release = Self.sampleCLIRelease()
        var config = CLIUpdateNotifier.Config(
            arguments: ["list"],
            environment: [:],
            isStderrTTY: true,
            currentVersion: "0.21.0",
            now: Date(timeIntervalSince1970: 1_797_500_000),
            cacheURL: dir.appending(path: "cache-fallback.json")
        )
        config.installKind = .standaloneCLI(directory: dir.appending(path: "bin"), binary: dir.appending(path: "bin/basalt"))
        config.stateURL = dir.appending(path: "state-fallback.json")
        let output = Mutex<[String]>([])
        let session = CLIUpdateNotifier.startIfEligible(
            config,
            writeStderr: { text in output.withLock { $0.append(text) } },
            fetch: { .update(release) },
            autoUpdate: { _ in .skipped("failed") }
        )
        await CLIUpdateNotifier.finish(
            session,
            currentVersion: "0.21.0",
            ansi: false,
            grace: nil,
            writeStderr: { text in output.withLock { $0.append(text) } }
        )
        #expect(output.withLock { $0.joined() }.contains("Update available: Basalt v0.21.0 → v0.22.0"))
    }

    @Test("UpdateCommand parses flags and handles homebrew and developmentBuild installs")
    func updateCommandHomebrewAndDevBuild() async throws {
        let parsed = try #require(try BasaltCLI.parseAsRoot(["update", "--check", "--force", "--json"]) as? UpdateCommand)
        #expect(parsed.check && parsed.force && parsed.json)

        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-update-hb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let verifiedRelease = Self.sampleCLIRelease()

        var brewReq = UpdateRequest(force: true)
        brewReq.currentVersion = "0.21.0"
        brewReq.installKind = .homebrew(formula: "goodmai/basalt/basalt")
        brewReq.cacheURL = dir.appending(path: "brew.json")
        let brewReport = await UpdateCommand.resolve(brewReq) { .update(verifiedRelease) }
        #expect(brewReport.status == "homebrew" && brewReport.command == "brew upgrade goodmai/basalt/basalt")
        #expect(brewReport.message.contains("brew upgrade goodmai/basalt/basalt"))

        var devReq = UpdateRequest(force: true)
        devReq.currentVersion = "0.21.0"
        devReq.installKind = .developmentBuild(URL(fileURLWithPath: "/repo/.build/release/Basalt"))
        devReq.cacheURL = dir.appending(path: "dev.json")
        let devReport = await UpdateCommand.resolve(devReq) { .update(verifiedRelease) }
        #expect(devReport.status == "developmentBuild")
    }

    @Test("UpdateCommand handles standaloneCLI check, missing assets, and verified JSON install")
    func updateCommandStandaloneAndJSON() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-update-cli-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let verifiedRelease = Self.sampleCLIRelease()
        let standalone = BasaltInstallKind.standaloneCLI(
            directory: dir.appending(path: "bin"),
            binary: dir.appending(path: "bin/basalt")
        )

        var checkReq = UpdateRequest(checkOnly: true, force: true)
        checkReq.currentVersion = "0.21.0"
        checkReq.installKind = standalone
        checkReq.cacheURL = dir.appending(path: "check.json")
        let checkReport = await UpdateCommand.resolve(checkReq) { .update(verifiedRelease) }
        #expect(checkReport.status == "updateAvailable" && checkReport.latestVersion == "0.22.0")

        let noAssetRelease = ReleaseUpdate(
            version: "0.22.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.22.0")!
        )
        var unverifiedReq = UpdateRequest(force: true)
        unverifiedReq.currentVersion = "0.21.0"
        unverifiedReq.installKind = standalone
        unverifiedReq.cacheURL = dir.appending(path: "unverified.json")
        let unverifiedReport = await UpdateCommand.resolve(unverifiedReq) { .update(noAssetRelease) }
        #expect(unverifiedReport.status == "unverified")

        var installReq = UpdateRequest(force: true, json: true)
        installReq.currentVersion = "0.21.0"
        installReq.installKind = standalone
        installReq.cacheURL = dir.appending(path: "install.json")
        let installedReport = await UpdateCommand.resolve(
            installReq,
            fetch: { .update(verifiedRelease) },
            installCLI: { _, _, _ in .updated(from: "0.21.0", to: "0.22.0") }
        )
        #expect(installedReport.status == "updated" && installedReport.latestVersion == "0.22.0")
        let encoded = try JSONEncoder().encode(installedReport)
        #expect(!encoded.isEmpty)
    }

    private static func sampleCLIRelease() -> ReleaseUpdate {
        ReleaseUpdate(
            version: "0.22.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.22.0")!,
            assets: [
                ReleaseAsset(
                    name: "basalt-v0.22.0-macos-arm64.tar.gz",
                    downloadURL: URL(string: "https://github.com/goodmai/basalt/releases/download/v0.22.0/basalt-v0.22.0-macos-arm64.tar.gz")!,
                    size: 1024,
                    digest: "sha256:" + String(repeating: "a", count: 64)
                )
            ]
        )
    }
}

@Suite("UpdateCheck, UpdateNotice self-update state, EN/RU L10n, and Light/Dark UI snapshots (#1457)")
struct AppAutoUpdateAndVisualTests {
    @MainActor
    @Test("UpdateCheck autoInstallUpdates defaults to true and AppModel stages writable app bundles")
    func appModelAutoStagesWhenEnabled() async throws {
        let suite = "basalt-autoupdate-1457-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        #expect(UpdateCheck.isAutoInstallEnabled(in: defaults))

        let model = try AppModel(
            launch: HelperLaunch(executable: URL(fileURLWithPath: "/usr/bin/false"), arguments: []),
            model: "org/model",
            storeURL: nil,
            drafts: DraftStore(load: { _ in "" }, save: { _, _ in })
        )
        let appURL = URL(fileURLWithPath: "/tmp/Basalt.app")
        let stagedURL = URL(fileURLWithPath: "/tmp/staging/Basalt.app")
        let updateWithAsset = Self.sampleAppUpdate()

        defaults.set(false, forKey: UpdateCheck.autoInstallKey)
        #expect(!UpdateCheck.isAutoInstallEnabled(in: defaults))
        await model.checkForUpdate(
            defaults: defaults,
            now: Date(timeIntervalSince1970: 1_797_600_000),
            installKind: .appBundle(appURL),
            stager: AppUpdateStager { _, _, _ in stagedURL },
            fetch: { updateWithAsset }
        )
        #expect(model.selfUpdatePhase == .idle)

        defaults.set(true, forKey: UpdateCheck.autoInstallKey)
        await model.checkForUpdate(
            defaults: defaults,
            now: Date(timeIntervalSince1970: 1_797_600_100),
            force: true,
            installKind: .appBundle(appURL),
            stager: AppUpdateStager { _, _, progress in
                progress(0.5)
                return stagedURL
            },
            fetch: { updateWithAsset }
        )
        #expect(model.selfUpdatePhase == .readyToRestart(version: "0.22.0", stagedPath: stagedURL))
    }

    @MainActor
    @Test("AppModel installAndRestart stops engine, handles swap failure safely, and relaunches on success")
    func appModelInstallAndRestart() async throws {
        let model = try AppModel(
            launch: HelperLaunch(executable: URL(fileURLWithPath: "/usr/bin/false"), arguments: []),
            model: "org/model",
            storeURL: nil,
            drafts: DraftStore(load: { _ in "" }, save: { _, _ in })
        )
        let appURL = URL(fileURLWithPath: "/tmp/Basalt.app")
        let stagedURL = URL(fileURLWithPath: "/tmp/staging/Basalt.app")
        model.updateNotice = UpdateNoticeState(
            available: Self.sampleAppUpdate(),
            selfUpdatePhase: .readyToRestart(version: "0.22.0", stagedPath: stagedURL)
        )

        let calls = Mutex<[String]>([])
        await model.installAndRestart(
            targetAppURL: appURL,
            stopEngine: { calls.withLock { $0.append("stop") } },
            install: { _, _ in throw SelfUpdateError.installFailed("disk full") },
            relaunch: { _ in calls.withLock { $0.append("relaunch") } },
            terminate: { calls.withLock { $0.append("terminate") } }
        )
        if case .failed = model.selfUpdatePhase {
        } else {
            Issue.record("Expected failed selfUpdatePhase when install throws")
        }
        #expect(calls.withLock { $0 } == ["stop"])

        model.updateNotice.selfUpdatePhase = .readyToRestart(version: "0.22.0", stagedPath: stagedURL)
        calls.withLock { $0.removeAll() }
        await model.installAndRestart(
            targetAppURL: appURL,
            stopEngine: { calls.withLock { $0.append("stop") } },
            install: { _, _ in calls.withLock { $0.append("install") } },
            relaunch: { _ in calls.withLock { $0.append("relaunch") } },
            terminate: { calls.withLock { $0.append("terminate") } }
        )
        #expect(model.selfUpdatePhase == .installed("0.22.0"))
        #expect(calls.withLock { $0 } == ["stop", "install", "relaunch", "terminate"])
    }

    private static func sampleAppUpdate() -> AvailableUpdate {
        AvailableUpdate(
            version: "0.22.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.22.0")!,
            title: "Basalt v0.22.0",
            notes: "- Self-update",
            assets: [
                ReleaseAsset(
                    name: "Basalt-0.22.0.zip",
                    downloadURL: URL(string: "https://github.com/goodmai/basalt/releases/download/v0.22.0/Basalt-0.22.0.zip")!,
                    size: 4096,
                    digest: "sha256:" + String(repeating: "d", count: 64)
                )
            ]
        )
    }

    @Test("EN and RU Localizable.strings contain matching auto-update keys and format specifiers")
    func localizationParityForAutoUpdateKeys() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let en = try #require(NSDictionary(contentsOf: root.appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: root.appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        let keys = [
            "Automatically download and install updates",
            "Install & Restart",
            "Basalt %@ is ready to install",
            "Downloading Basalt %@… %lld%%",
            "Verifying Basalt %@…",
            "Basalt %@ installed",
            "Verified v%@ → v%@",
            "Update failed: %@",
            "Update ready: v%@",
            "Downloading update… %lld%%",
            "Verifying update…",
        ]
        for key in keys {
            #expect(en[key] != nil, "Missing EN key: \(key)")
            #expect(ru[key] != nil, "Missing RU key: \(key)")
        }
    }

    @MainActor
    @Test("Renders UpdateBannerView (readyToRestart & downloading), MenuBarContent, and SettingsView across Light and Dark modes")
    func rendersAutoUpdateScreenshotsLightAndDark() async throws {
        let model = try await VisualSceneFixtures.makeAppModel(phase: .ready(port: 58_210), withSummaries: true)
        let update = AvailableUpdate(
            version: "0.22.0",
            url: URL(string: "https://github.com/goodmai/basalt/releases/tag/v0.22.0")!,
            title: "Basalt v0.22.0 — Background Self-Update",
            notes: "- Verified SHA-256 + codesign background self-update.",
            publishedAt: Date(timeIntervalSince1970: 1_797_600_000)
        )
        model.updateNotice = UpdateNoticeState(
            available: update,
            lastChecked: update.publishedAt,
            checkStatus: .updateAvailable(update.version),
            selfUpdatePhase: .readyToRestart(version: "0.22.0", stagedPath: URL(fileURLWithPath: "/tmp/Basalt.app"))
        )

        let bannerSpec = VisualSceneSpec(id: VisualSceneID("autoupdate.banner.ready"), width: 1080, height: 680)
        let readyLight = try OffscreenSceneRenderer.render(RootView(model: model), spec: bannerSpec, variant: .lightStandard)
        let readyDark = try OffscreenSceneRenderer.render(RootView(model: model), spec: bannerSpec, variant: .darkStandard)
        #expect(readyLight.width == 2160 && !readyLight.png.isEmpty)
        #expect(readyDark.width == 2160 && !readyDark.png.isEmpty)

        let settingsSpec = VisualSceneSpec(id: VisualSceneID("autoupdate.settings"), width: 520, height: 480)
        let settingsLight = try OffscreenSceneRenderer.render(
            SettingsView(keychain: .memory(), model: model),
            spec: settingsSpec,
            variant: .lightStandard
        )
        let settingsDark = try OffscreenSceneRenderer.render(
            SettingsView(keychain: .memory(), model: model),
            spec: settingsSpec,
            variant: .darkStandard
        )
        #expect(settingsLight.width == 1040 && !settingsLight.png.isEmpty)
        #expect(settingsDark.width == 1040 && !settingsDark.png.isEmpty)

        let menuSpec = VisualSceneSpec(id: .menuBarPopover, width: 320, height: 500)
        let menuDark = try OffscreenSceneRenderer.render(MenuBarContent(model: model) {}, spec: menuSpec, variant: .darkStandard)
        #expect(menuDark.width > 0 && !menuDark.png.isEmpty)

        model.updateNotice.selfUpdatePhase = .downloading(0.64)
        let downloadingLight = try OffscreenSceneRenderer.render(RootView(model: model), spec: bannerSpec, variant: .lightStandard)
        let downloadingDark = try OffscreenSceneRenderer.render(RootView(model: model), spec: bannerSpec, variant: .darkStandard)
        #expect(!downloadingLight.png.isEmpty && !downloadingDark.png.isEmpty)

        if let exportPath = ProcessInfo.processInfo.environment["BASALT_AUTO_UPDATE_SCREENSHOT_DIR"], !exportPath.isEmpty {
            let outDir = URL(fileURLWithPath: exportPath)
            try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
            try readyLight.png.write(to: outDir.appending(path: "auto_update_banner_ready_light.png"), options: .atomic)
            try readyDark.png.write(to: outDir.appending(path: "auto_update_banner_ready_dark.png"), options: .atomic)
            try downloadingLight.png.write(to: outDir.appending(path: "auto_update_banner_downloading_light.png"), options: .atomic)
            try downloadingDark.png.write(to: outDir.appending(path: "auto_update_banner_downloading_dark.png"), options: .atomic)
            try settingsLight.png.write(to: outDir.appending(path: "auto_update_settings_light.png"), options: .atomic)
            try settingsDark.png.write(to: outDir.appending(path: "auto_update_settings_dark.png"), options: .atomic)
            try menuDark.png.write(to: outDir.appending(path: "auto_update_menubar_dark.png"), options: .atomic)
        }
    }
}
