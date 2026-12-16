import AppKit
import BasaltAppCore
import BasaltCore
import Foundation

public struct AppUpdateStager: Sendable {
    public var stage: @Sendable (AvailableUpdate, URL, @escaping @Sendable (Double) -> Void) async throws -> URL

    public init(_ stage: @escaping @Sendable (AvailableUpdate, URL, @escaping @Sendable (Double) -> Void) async throws -> URL) {
        self.stage = stage
    }
}

extension AppModel {
    public nonisolated static func defaultAppInstallKind() -> BasaltInstallKind {
        let executable = Bundle.main.executableURL
            ?? URL(fileURLWithPath: CommandLine.arguments.first ?? "/usr/bin/false")
        let bundle = Bundle.main.bundleURL.pathExtension.lowercased() == "app" ? Bundle.main.bundleURL : nil
        return SelfUpdateCore.detectInstallKind(executableURL: executable, bundleURL: bundle)
    }

    public nonisolated static func defaultAppBundleURL() -> URL? {
        if case .appBundle(let url) = defaultAppInstallKind() {
            return url
        }
        return nil
    }

    public func stageUpdate(
        _ update: AvailableUpdate,
        appURL: URL,
        ignoreBackoff: Bool = false,
        stager: AppUpdateStager? = nil
    ) async {
        selfUpdateEpoch &+= 1
        let epoch = selfUpdateEpoch
        updateNotice.selfUpdatePhase = .downloading(0)
        let onProgress: @Sendable (Double) -> Void = { [weak self] fraction in
            Task { @MainActor [weak self] in
                guard let self, self.selfUpdateEpoch == epoch else { return }
                if fraction >= 1.0 {
                    self.updateNotice.selfUpdatePhase = .verifying
                } else {
                    self.updateNotice.selfUpdatePhase = .downloading(max(0, min(1, fraction)))
                }
            }
        }
        do {
            if let stager {
                let stagedURL = try await stager.stage(update, appURL, onProgress)
                guard selfUpdateEpoch == epoch else { return }
                updateNotice.selfUpdatePhase = .readyToRestart(version: update.version, stagedPath: stagedURL)
                return
            }
            let result = try await SelfUpdateInstaller.stageApp(
                release: update.asReleaseUpdate,
                currentVersion: HealthResponse.version,
                targetAppURL: appURL,
                ignoreBackoff: ignoreBackoff,
                onProgress: onProgress
            )
            guard selfUpdateEpoch == epoch else { return }
            switch result {
            case .stagedApp(let version, let stagedPath):
                updateNotice.selfUpdatePhase = .readyToRestart(version: version, stagedPath: stagedPath)
            case .upToDate, .skipped, .updated:
                updateNotice.selfUpdatePhase = .idle
            }
        } catch {
            guard selfUpdateEpoch == epoch else { return }
            updateNotice.selfUpdatePhase = .failed(error.localizedDescription)
        }
    }

    public func retryStagedUpdate(appURL: URL? = AppModel.defaultAppBundleURL()) async {
        guard let update, let appURL, update.hasVerifiedAppAsset else { return }
        await stageUpdate(update, appURL: appURL, ignoreBackoff: true)
    }

    public func installAndRestart(
        targetAppURL: URL? = AppModel.defaultAppBundleURL(),
        stopEngine: (@MainActor () async -> Void)? = nil,
        install: (@Sendable (URL, URL) throws -> Void)? = nil,
        relaunch: (@Sendable (URL) throws -> Void)? = nil,
        terminate: (@MainActor () -> Void)? = nil
    ) async {
        guard case .readyToRestart(let version, let stagedURL) = updateNotice.selfUpdatePhase,
              let targetURL = targetAppURL else {
            return
        }
        selfUpdateEpoch &+= 1
        let epoch = selfUpdateEpoch
        if let stopEngine {
            await stopEngine()
        } else {
            await stop()
        }
        guard selfUpdateEpoch == epoch else { return }
        do {
            if let install {
                try install(stagedURL, targetURL)
            } else {
                try SelfUpdateInstaller.installStagedApp(stagedAppURL: stagedURL, targetAppURL: targetURL)
            }
            updateNotice.selfUpdatePhase = .installed(version)
            if let relaunch {
                try relaunch(targetURL)
            } else {
                try SelfUpdateInstaller.relaunchApp(at: targetURL)
            }
            if let terminate {
                terminate()
            } else {
                NSApplication.shared.terminate(nil)
            }
        } catch {
            updateNotice.selfUpdatePhase = .failed(error.localizedDescription)
        }
    }
}
