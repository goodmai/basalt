import BasaltAppCore
import BasaltCore
import Foundation

extension AppModel {
    public var update: AvailableUpdate? { updateNotice.available }
    public var visibleUpdate: AvailableUpdate? { updateNotice.visibleUpdate }
    public var isCheckingForUpdate: Bool { updateNotice.isChecking }
    public var lastUpdateCheck: Date? { updateNotice.lastChecked }
    public var selfUpdatePhase: SelfUpdatePhase { updateNotice.selfUpdatePhase }

    public func checkForUpdate(
        defaults: UserDefaults = .standard,
        now: Date = Date(),
        force: Bool = false,
        installKind: BasaltInstallKind = AppModel.defaultAppInstallKind(),
        stager: AppUpdateStager? = nil,
        fetch: @Sendable () async -> AvailableUpdate? = { await UpdateCheck.latest() }
    ) async {
        let last = defaults.object(forKey: UpdateCheck.lastKey) as? Date
        if updateNotice.lastChecked == nil {
            updateNotice.lastChecked = last
        }
        updateNotice.dismissedVersion = defaults.string(forKey: UpdateCheck.dismissedVersionKey)
        updateNotice.notifiedVersion = defaults.string(forKey: UpdateCheck.notifiedVersionKey)
        if !force {
            guard defaults.object(forKey: UpdateCheck.enabledKey) as? Bool ?? true,
                  UpdateCheck.due(last: last, now: now) else { return }
        }
        updateCheckEpoch &+= 1
        let epoch = updateCheckEpoch
        updateNotice.isChecking = true
        updateNotice.checkStatus = .checking
        let found = await fetch()
        guard updateCheckEpoch == epoch else { return }
        defaults.set(now, forKey: UpdateCheck.lastKey)
        if let newlyNotified = updateNotice.applyCheckResult(found, checkedAt: now) {
            defaults.set(newlyNotified.version, forKey: UpdateCheck.notifiedVersionKey)
            updateFound(newlyNotified)
        }
        guard let found,
              UpdateCheck.isAutoInstallEnabled(in: defaults),
              case .appBundle(let appURL) = installKind,
              found.hasVerifiedAppAsset,
              updateNotice.stagedVersion != found.version,
              stager != nil || SelfUpdateInstaller.isWritableBundle(appURL) else {
            return
        }
        await stageUpdate(found, appURL: appURL, ignoreBackoff: force, stager: stager)
    }

    public func dismissUpdate(defaults: UserDefaults = .standard) {
        updateNotice.dismissCurrent()
        if let dismissed = updateNotice.dismissedVersion {
            defaults.set(dismissed, forKey: UpdateCheck.dismissedVersionKey)
        }
    }
}
