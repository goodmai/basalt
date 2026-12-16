import Foundation

public struct SelfUpdatePaths: Sendable, Equatable {
    public var stateURL: URL
    public var lockURL: URL
    public var stagingRootURL: URL

    public init(
        stateURL: URL = SelfUpdateCore.defaultStateURL,
        lockURL: URL = SelfUpdateCore.defaultLockURL,
        stagingRootURL: URL = SelfUpdateCore.defaultStagingRootURL
    ) {
        self.stateURL = stateURL
        self.lockURL = lockURL
        self.stagingRootURL = stagingRootURL
    }

    public static let `default` = SelfUpdatePaths()
}

public struct SelfUpdateEnvironment: Sendable {
    public var paths: SelfUpdatePaths
    public var downloadClient: UpdateDownloadClient
    public var verifyCLISmoke: @Sendable (URL) async throws -> Void
    public var verifyCodesign: @Sendable (URL) async throws -> Void
    public var now: @Sendable () -> Date

    public var stateURL: URL { paths.stateURL }
    public var lockURL: URL { paths.lockURL }
    public var stagingRootURL: URL { paths.stagingRootURL }

    public init(
        paths: SelfUpdatePaths = .default,
        downloadClient: UpdateDownloadClient = .live(),
        verifyCLISmoke: @escaping @Sendable (URL) async throws -> Void = SelfUpdateInstaller.defaultVerifyCLISmoke,
        verifyCodesign: @escaping @Sendable (URL) async throws -> Void = SelfUpdateInstaller.defaultVerifyCodesign,
        now: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.paths = paths
        self.downloadClient = downloadClient
        self.verifyCLISmoke = verifyCLISmoke
        self.verifyCodesign = verifyCodesign
        self.now = now
    }

    public static func live() -> SelfUpdateEnvironment {
        SelfUpdateEnvironment()
    }
}

public enum SelfUpdateResult: Sendable, Equatable {
    case updated(from: String, to: String)
    case stagedApp(version: String, stagedPath: URL)
    case upToDate
    case skipped(String)
}

public enum SelfUpdateInstaller {
    public static func isWritableDirectory(_ url: URL) -> Bool {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        return FileManager.default.isWritableFile(atPath: url.path)
    }

    public static func isWritableBundle(_ appURL: URL) -> Bool {
        isWritableDirectory(appURL) && isWritableDirectory(appURL.deletingLastPathComponent())
    }

    public static func installCLI(
        release: ReleaseUpdate,
        currentVersion: String,
        directory: URL,
        binary: URL,
        environment: SelfUpdateEnvironment = .live(),
        ignoreBackoff: Bool = false
    ) async throws(SelfUpdateError) -> SelfUpdateResult {
        guard ReleaseUpdateCheckCore.isNewer(release.version, than: currentVersion) || ignoreBackoff else {
            return .upToDate
        }
        guard isWritableDirectory(directory) else {
            throw .installFailed("install directory is not writable: \(directory.path)")
        }
        guard let asset = SelfUpdateCore.selectCLIAsset(in: release) else {
            throw .missingAsset("basalt-macos-arm64.tar.gz")
        }
        return try await runLocked(lockURL: environment.lockURL) {
            try await performCLIInstall(
                CLIInstallContext(
                    asset: asset,
                    release: release,
                    currentVersion: currentVersion,
                    directory: directory,
                    binaryName: binary.lastPathComponent,
                    environment: environment,
                    ignoreBackoff: ignoreBackoff
                )
            )
        }
    }

    public static func stageApp(
        release: ReleaseUpdate,
        currentVersion: String,
        targetAppURL: URL,
        environment: SelfUpdateEnvironment = .live(),
        ignoreBackoff: Bool = false,
        onProgress: @escaping @Sendable (Double) -> Void = { _ in }
    ) async throws(SelfUpdateError) -> SelfUpdateResult {
        guard ReleaseUpdateCheckCore.isNewer(release.version, than: currentVersion) else {
            return .upToDate
        }
        guard isWritableBundle(targetAppURL) else {
            return .skipped("application bundle is not writable")
        }
        guard let asset = SelfUpdateCore.selectAppAsset(in: release) else {
            throw .missingAsset("Basalt-\(ReleaseUpdateCheckCore.normalizeVersion(release.version)).zip")
        }
        return try await runLocked(lockURL: environment.lockURL) {
            try await performAppStage(
                asset: asset,
                release: release,
                currentVersion: currentVersion,
                environment: environment,
                ignoreBackoff: ignoreBackoff,
                onProgress: onProgress
            )
        }
    }

    public static func defaultVerifyCLISmoke(_ binaryURL: URL) async throws {
        let result = try await SelfUpdateSubprocess.run(
            executable: binaryURL.path,
            arguments: ["--version"],
            timeout: .seconds(5)
        )
        guard result.exitCode == 0 else {
            throw SelfUpdateError.verificationFailed("staged CLI --version exited \(result.exitCode)")
        }
    }

    public static func defaultVerifyCodesign(_ appURL: URL) async throws {
        let result = try await SelfUpdateSubprocess.run(
            executable: "/usr/bin/codesign",
            arguments: ["--verify", "--deep", "--strict", appURL.path],
            timeout: .seconds(20)
        )
        guard result.exitCode == 0 else {
            let detail = result.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            throw SelfUpdateError.verificationFailed(detail.isEmpty ? "codesign verification failed" : detail)
        }
    }
}

extension SelfUpdateInstaller {
    private struct CLIInstallContext: Sendable {
        var asset: ReleaseAsset
        var release: ReleaseUpdate
        var currentVersion: String
        var directory: URL
        var binaryName: String
        var environment: SelfUpdateEnvironment
        var ignoreBackoff: Bool
    }

    private static func performCLIInstall(_ ctx: CLIInstallContext) async throws(SelfUpdateError) -> SelfUpdateResult {
        let now = ctx.environment.now()
        let state = SelfUpdateCore.loadState(at: ctx.environment.stateURL)
        if !ctx.ignoreBackoff,
           !SelfUpdateCore.shouldAttemptAutoUpdate(
               state: state,
               targetVersion: ctx.release.version,
               currentVersion: ctx.currentVersion,
               now: now
           ) {
            return .skipped("backoff active or already installed")
        }
        do {
            let stagingDir = try makeStagingDirectory(root: ctx.environment.stagingRootURL, version: ctx.release.version)
            defer { try? FileManager.default.removeItem(at: stagingDir) }
            let archiveURL = try await downloadAndVerify(
                asset: ctx.asset,
                release: ctx.release,
                stagingDir: stagingDir,
                filename: "basalt-cli.tar.gz",
                downloadClient: ctx.environment.downloadClient
            ) { _ in }
            let extracted = try await inspectAndExtractTar(archiveURL: archiveURL, stagingDir: stagingDir)
            let stagedFolder = try locateCLIContentRoot(in: extracted)
            let stagedBinary = stagedFolder.appending(path: "basalt")
            try ensureExecutable(at: stagedBinary)
            try await verifyWith(stagedBinary, verifier: ctx.environment.verifyCLISmoke)
            try swapCLIItems(from: stagedFolder, into: ctx.directory, targetBinaryName: ctx.binaryName)
            SelfUpdateCore.saveState(SelfUpdateCore.recordSuccess(state: state, version: ctx.release.version, now: now), at: ctx.environment.stateURL)
            return .updated(
                from: ReleaseUpdateCheckCore.normalizeVersion(ctx.currentVersion),
                to: ReleaseUpdateCheckCore.normalizeVersion(ctx.release.version)
            )
        } catch {
            let failed = SelfUpdateCore.recordFailure(state: state, version: ctx.release.version, error: error.description, now: now)
            SelfUpdateCore.saveState(failed, at: ctx.environment.stateURL)
            throw error
        }
    }

    private static func performAppStage(
        asset: ReleaseAsset,
        release: ReleaseUpdate,
        currentVersion: String,
        environment: SelfUpdateEnvironment,
        ignoreBackoff: Bool,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws(SelfUpdateError) -> SelfUpdateResult {
        let now = environment.now()
        let state = SelfUpdateCore.loadState(at: environment.stateURL)
        if !ignoreBackoff,
           !SelfUpdateCore.shouldAttemptAutoUpdate(
               state: state,
               targetVersion: release.version,
               currentVersion: currentVersion,
               now: now
           ) {
            return .skipped("backoff active or already installed")
        }
        let stagingDir = try makeStagingDirectory(root: environment.stagingRootURL, version: release.version)
        var keepStaging = false
        defer { if !keepStaging { try? FileManager.default.removeItem(at: stagingDir) } }
        do {
            let archiveURL = try await downloadAndVerify(
                asset: asset,
                release: release,
                stagingDir: stagingDir,
                filename: "Basalt.zip",
                downloadClient: environment.downloadClient,
                onProgress: onProgress
            )
            let extracted = try await inspectAndExtractZip(archiveURL: archiveURL, stagingDir: stagingDir)
            let stagedApp = try locateAppBundle(in: extracted)
            try validateAppBundle(at: stagedApp, expectedVersion: release.version)
            try await verifyWith(stagedApp, verifier: environment.verifyCodesign)
            try? FileManager.default.removeItem(at: archiveURL)
            cleanupStaleStaging(root: environment.stagingRootURL, keeping: stagingDir)
            keepStaging = true
            return .stagedApp(version: ReleaseUpdateCheckCore.normalizeVersion(release.version), stagedPath: stagedApp)
        } catch {
            let failed = SelfUpdateCore.recordFailure(state: state, version: release.version, error: error.description, now: now)
            SelfUpdateCore.saveState(failed, at: environment.stateURL)
            throw error
        }
    }

    private static func runLocked<T: Sendable>(
        lockURL: URL,
        operation: () async throws -> T
    ) async throws(SelfUpdateError) -> T {
        do {
            return try await SelfUpdateLock.withLock(at: lockURL, operation: operation)
        } catch let error as SelfUpdateError {
            throw error
        } catch {
            throw .installFailed(error.localizedDescription)
        }
    }

    private static func verifyWith(
        _ url: URL,
        verifier: @Sendable (URL) async throws -> Void
    ) async throws(SelfUpdateError) {
        do {
            try await verifier(url)
        } catch let error as SelfUpdateError {
            throw error
        } catch {
            throw .verificationFailed(error.localizedDescription)
        }
    }
}

extension SelfUpdateInstaller {
    static func swapCLIItems(
        from stagedFolder: URL,
        into targetDirectory: URL,
        targetBinaryName: String
    ) throws(SelfUpdateError) {
        let fm = FileManager.default
        let items: [URL]
        do {
            items = try fm.contentsOfDirectory(at: stagedFolder, includingPropertiesForKeys: nil)
        } catch {
            throw .installFailed("cannot enumerate staged CLI files: \(error.localizedDescription)")
        }
        var backups: [(target: URL, backup: URL?)] = []
        do {
            for stagedItem in items {
                let name = stagedItem.lastPathComponent == "basalt" ? targetBinaryName : stagedItem.lastPathComponent
                let targetItem = targetDirectory.appending(path: name)
                let backupItem = try replaceAtomically(stagedItem: stagedItem, targetItem: targetItem)
                backups.append((targetItem, backupItem))
            }
            for entry in backups {
                if let backup = entry.backup {
                    try? fm.removeItem(at: backup)
                }
            }
        } catch {
            rollback(backups)
            throw error
        }
    }

    public static func installStagedApp(
        stagedAppURL: URL,
        targetAppURL: URL,
        stateURL: URL = SelfUpdateCore.defaultStateURL,
        now: Date = Date()
    ) throws(SelfUpdateError) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: stagedAppURL.appending(path: "Contents/MacOS/Basalt").path) else {
            throw .installFailed("staged app bundle is missing at \(stagedAppURL.path)")
        }
        guard isWritableBundle(targetAppURL) else {
            throw .installFailed("application bundle is not writable: \(targetAppURL.path)")
        }
        let backup = try replaceAtomically(stagedItem: stagedAppURL, targetItem: targetAppURL)
        guard fm.isExecutableFile(atPath: targetAppURL.appending(path: "Contents/MacOS/Basalt").path) else {
            rollback([(targetAppURL, backup)])
            throw .installFailed("swapped application binary is not executable")
        }
        if let backup {
            try? fm.removeItem(at: backup)
        }
        let extractedDir = stagedAppURL.deletingLastPathComponent()
        let versionDir = extractedDir.deletingLastPathComponent()
        if extractedDir.lastPathComponent == "extracted",
           versionDir.deletingLastPathComponent().lastPathComponent == "staging" {
            try? fm.removeItem(at: versionDir)
        }
        let plistURL = targetAppURL.appending(path: "Contents/Info.plist")
        if let data = ReleaseUpdateCheckCore.readRegularFile(at: plistURL, maxBytes: 1024 * 1024),
           let plist = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
           let ver = plist["CFBundleShortVersionString"] as? String {
            let state = SelfUpdateCore.loadState(at: stateURL)
            SelfUpdateCore.saveState(SelfUpdateCore.recordSuccess(state: state, version: ver, now: now), at: stateURL)
        }
    }

    public static func relaunchApp(
        at appURL: URL,
        currentPID: Int32 = ProcessInfo.processInfo.processIdentifier
    ) throws(SelfUpdateError) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = [
            "-c",
            "pid=\"$1\"; app=\"$2\"; while kill -0 \"$pid\" 2>/dev/null; do sleep 0.1; done; exec /usr/bin/open -n \"$app\"",
            "_",
            "\(currentPID)",
            appURL.path,
        ]
        process.environment = SelfUpdateSubprocess.scrubbedEnvironment()
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            throw .installFailed("failed to launch relaunch helper: \(error.localizedDescription)")
        }
    }

    private static func replaceAtomically(stagedItem: URL, targetItem: URL) throws(SelfUpdateError) -> URL? {
        let fm = FileManager.default
        let parent = targetItem.deletingLastPathComponent()
        let tempNew = parent.appending(path: ".\(targetItem.lastPathComponent).new.\(UUID().uuidString)")
        let prev = parent.appending(path: "\(targetItem.lastPathComponent).prev")
        do {
            try fm.copyItem(at: stagedItem, to: tempNew)
        } catch {
            try? fm.removeItem(at: tempNew)
            throw .installFailed("failed staging copy to \(parent.path): \(error.localizedDescription)")
        }
        var createdBackup: URL?
        if fm.fileExists(atPath: targetItem.path) {
            try? fm.removeItem(at: prev)
            do {
                try fm.moveItem(at: targetItem, to: prev)
                createdBackup = prev
            } catch {
                try? fm.removeItem(at: tempNew)
                throw .installFailed("failed backing up \(targetItem.path): \(error.localizedDescription)")
            }
        }
        do {
            try fm.moveItem(at: tempNew, to: targetItem)
            return createdBackup
        } catch {
            try? fm.removeItem(at: tempNew)
            if let createdBackup {
                try? fm.moveItem(at: createdBackup, to: targetItem)
            }
            throw .installFailed("failed placing \(targetItem.path): \(error.localizedDescription)")
        }
    }

    private static func rollback(_ backups: [(target: URL, backup: URL?)]) {
        let fm = FileManager.default
        for entry in backups.reversed() {
            try? fm.removeItem(at: entry.target)
            if let backup = entry.backup, fm.fileExists(atPath: backup.path) {
                try? fm.moveItem(at: backup, to: entry.target)
            }
        }
    }
}
