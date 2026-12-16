import ArgumentParser
import BasaltCore
import Foundation

public struct UpdateRequest: Sendable {
    public var checkOnly: Bool
    public var force: Bool
    public var json: Bool
    public var currentVersion: String
    public var installKind: BasaltInstallKind
    public var cacheURL: URL
    public var environment: SelfUpdateEnvironment

    public init(checkOnly: Bool = false, force: Bool = false, json: Bool = false) {
        self.checkOnly = checkOnly
        self.force = force
        self.json = json
        self.currentVersion = HealthResponse.version
        self.installKind = CLIUpdatePolicy.defaultInstallKind()
        self.cacheURL = ReleaseUpdateCheckCore.defaultCacheURL
        self.environment = .live()
    }
}

public struct UpdateCommandReport: Sendable, Equatable, Codable {
    public var status: String
    public var currentVersion: String
    public var latestVersion: String?
    public var installKind: String
    public var message: String
    public var releaseURL: String?
    public var command: String?

    public init(
        status: String,
        currentVersion: String,
        latestVersion: String? = nil,
        installKind: String,
        message: String
    ) {
        self.status = status
        self.currentVersion = currentVersion
        self.latestVersion = latestVersion
        self.installKind = installKind
        self.message = message
        self.releaseURL = nil
        self.command = nil
    }
}

public struct UpdateCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "update",
        abstract: "Check for and install Basalt updates."
    )

    @Flag(name: .long, help: "Check for an available update without installing")
    public var check: Bool = false

    @Flag(name: .long, help: "Force a fresh release check and bypass retry backoff")
    public var force: Bool = false

    @Flag(name: .long, help: "Output result as JSON")
    public var json: Bool = false

    public init() {}

    public mutating func run() async throws {
        let request = UpdateRequest(checkOnly: check, force: force, json: json)
        let report = await Self.resolve(request)
        if json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(report)
            print(String(decoding: data, as: UTF8.self))
            if report.status == "failed" { throw ExitCode.failure }
            return
        }
        print(report.message)
        if report.status == "failed" {
            throw ExitCode.failure
        }
    }
}

extension UpdateCommand {
    public static func resolve(
        _ request: UpdateRequest,
        fetch: @Sendable () async -> ReleaseFetchOutcome = {
            await ReleaseUpdateCheckCore.fetchOutcome(current: HealthResponse.version, timeout: 10)
        },
        installCLI: (@Sendable (ReleaseUpdate, URL, URL) async throws -> SelfUpdateResult)? = nil
    ) async -> UpdateCommandReport {
        let current = ReleaseUpdateCheckCore.normalizeVersion(request.currentVersion)
        let kindLabel = installKindLabel(request.installKind)
        guard let outcome = await fetchRelease(request: request, fetch: fetch) else {
            return UpdateCommandReport(
                status: "failed",
                currentVersion: current,
                installKind: kindLabel,
                message: "Could not check GitHub Releases for updates."
            )
        }
        guard let update = outcome.release else {
            return UpdateCommandReport(
                status: "upToDate",
                currentVersion: current,
                latestVersion: current,
                installKind: kindLabel,
                message: "Basalt v\(current) is up to date."
            )
        }
        if request.checkOnly {
            return checkOnlyReport(update: update, current: current, kindLabel: kindLabel)
        }
        return await performInstall(request: request, update: update, installCLI: installCLI)
    }

    private struct FetchedResult: Sendable {
        var release: ReleaseUpdate?
    }

    private static func fetchRelease(
        request: UpdateRequest,
        fetch: @Sendable () async -> ReleaseFetchOutcome
    ) async -> FetchedResult? {
        let now = request.environment.now()
        if !request.force {
            let cached = ReleaseUpdateCheckCore.cachedUpdateIfFresh(
                current: request.currentVersion,
                now: now,
                cacheURL: request.cacheURL
            )
            if cached.isFresh {
                return FetchedResult(release: cached.update)
            }
        }
        switch await fetch() {
        case .update(let release):
            let valid = ReleaseUpdateCheckCore.isNewer(release.version, than: request.currentVersion) ? release : nil
            ReleaseUpdateCheckCore.saveCache(
                ReleaseUpdateCacheEntry(checkedAt: now, currentVersion: request.currentVersion, latest: valid),
                at: request.cacheURL
            )
            return FetchedResult(release: valid)
        case .upToDate:
            ReleaseUpdateCheckCore.saveCache(
                ReleaseUpdateCacheEntry(checkedAt: now, currentVersion: request.currentVersion, latest: nil),
                at: request.cacheURL
            )
            return FetchedResult(release: nil)
        case .failed:
            return nil
        }
    }

    private static func checkOnlyReport(
        update: ReleaseUpdate,
        current: String,
        kindLabel: String
    ) -> UpdateCommandReport {
        let suffix = hasVerifiedCLIAsset(in: update) ? "" : " (no verified CLI archive attached; download from GitHub)"
        var report = UpdateCommandReport(
            status: "updateAvailable",
            currentVersion: current,
            latestVersion: update.version,
            installKind: kindLabel,
            message: "Update available: Basalt v\(current) → v\(update.version) (\(update.url.absoluteString))\(suffix)"
        )
        report.releaseURL = update.url.absoluteString
        return report
    }

    private static func performInstall(
        request: UpdateRequest,
        update: ReleaseUpdate,
        installCLI: (@Sendable (ReleaseUpdate, URL, URL) async throws -> SelfUpdateResult)?
    ) async -> UpdateCommandReport {
        let current = ReleaseUpdateCheckCore.normalizeVersion(request.currentVersion)
        let kindLabel = installKindLabel(request.installKind)
        var report: UpdateCommandReport
        switch request.installKind {
        case .homebrew(let formula):
            let cmd = "brew upgrade \(formula)"
            report = UpdateCommandReport(
                status: "homebrew",
                currentVersion: current,
                latestVersion: update.version,
                installKind: kindLabel,
                message: "Basalt v\(update.version) is available (installed via Homebrew). Run: \(cmd)"
            )
            report.command = cmd
        case .developmentBuild(let path):
            report = UpdateCommandReport(
                status: "developmentBuild",
                currentVersion: current,
                latestVersion: update.version,
                installKind: kindLabel,
                message: "Refusing to auto-update development build at \(path.path). Pull and rebuild from source."
            )
        case .appBundle(let appURL):
            report = UpdateCommandReport(
                status: "appBundle",
                currentVersion: current,
                latestVersion: update.version,
                installKind: kindLabel,
                message: "CLI is inside \(appURL.path). Update via Basalt.app or `brew upgrade --cask basalt`."
            )
        case .standaloneCLI(let directory, let binary):
            report = await installStandalone(
                request: request,
                update: update,
                directory: directory,
                binary: binary,
                installCLI: installCLI
            )
        }
        report.releaseURL = update.url.absoluteString
        return report
    }
}

extension UpdateCommand {
    private static func installStandalone(
        request: UpdateRequest,
        update: ReleaseUpdate,
        directory: URL,
        binary: URL,
        installCLI: (@Sendable (ReleaseUpdate, URL, URL) async throws -> SelfUpdateResult)?
    ) async -> UpdateCommandReport {
        let current = ReleaseUpdateCheckCore.normalizeVersion(request.currentVersion)
        let kindLabel = installKindLabel(request.installKind)
        guard hasVerifiedCLIAsset(in: update) else {
            return UpdateCommandReport(
                status: "unverified",
                currentVersion: current,
                latestVersion: update.version,
                installKind: kindLabel,
                message: "Update v\(update.version) has no verified CLI archive or SHA-256 checksum. Download manually from \(update.url.absoluteString)"
            )
        }
        do {
            let result = if let installCLI {
                try await installCLI(update, directory, binary)
            } else {
                try await SelfUpdateInstaller.installCLI(
                    release: update,
                    currentVersion: request.currentVersion,
                    directory: directory,
                    binary: binary,
                    environment: request.environment,
                    ignoreBackoff: request.force
                )
            }
            return reportForInstallResult(result, update: update, current: current, kindLabel: kindLabel)
        } catch {
            return UpdateCommandReport(
                status: "failed",
                currentVersion: current,
                latestVersion: update.version,
                installKind: kindLabel,
                message: "Update to v\(update.version) failed: \(error)"
            )
        }
    }

    private static func reportForInstallResult(
        _ result: SelfUpdateResult,
        update: ReleaseUpdate,
        current: String,
        kindLabel: String
    ) -> UpdateCommandReport {
        switch result {
        case .updated(let from, let to):
            return UpdateCommandReport(
                status: "updated",
                currentVersion: from,
                latestVersion: to,
                installKind: kindLabel,
                message: "Updated Basalt v\(from) → v\(to) (active on next launch)"
            )
        case .upToDate:
            return UpdateCommandReport(
                status: "upToDate",
                currentVersion: current,
                latestVersion: update.version,
                installKind: kindLabel,
                message: "Basalt v\(current) is up to date."
            )
        case .skipped(let reason):
            return UpdateCommandReport(
                status: "skipped",
                currentVersion: current,
                latestVersion: update.version,
                installKind: kindLabel,
                message: "Skipped update to v\(update.version): \(reason). Pass --force to retry."
            )
        case .stagedApp(let version, let path):
            return UpdateCommandReport(
                status: "stagedApp",
                currentVersion: current,
                latestVersion: version,
                installKind: kindLabel,
                message: "Staged Basalt v\(version) at \(path.path)"
            )
        }
    }

    private static func hasVerifiedCLIAsset(in release: ReleaseUpdate) -> Bool {
        guard let asset = SelfUpdateCore.selectCLIAsset(in: release) else { return false }
        return SelfUpdateCore.parseDigest(asset.digest) != nil
            || SelfUpdateCore.selectChecksumManifestAsset(in: release) != nil
    }

    private static func installKindLabel(_ kind: BasaltInstallKind) -> String {
        switch kind {
        case .appBundle: return "appBundle"
        case .standaloneCLI: return "standaloneCLI"
        case .homebrew: return "homebrew"
        case .developmentBuild: return "developmentBuild"
        }
    }
}
