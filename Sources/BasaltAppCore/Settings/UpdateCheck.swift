import BasaltCore
import Foundation

public struct AvailableUpdate: Sendable, Equatable {
    public var version: String
    public var url: URL
    public var title: String
    public var notes: String
    public var publishedAt: Date?

    public init(
        version: String,
        url: URL,
        title: String = "",
        notes: String = "",
        publishedAt: Date? = nil
    ) {
        self.version = version
        self.url = url
        self.title = title
        self.notes = notes
        self.publishedAt = publishedAt
    }

    public init(release: ReleaseUpdate) {
        self.version = release.version
        self.url = release.url
        self.title = release.title
        self.notes = release.notes
        self.publishedAt = release.publishedAt
    }

    public var displayTitle: String {
        title.isEmpty ? "Basalt v\(version)" : title
    }
}

public struct UpdateNoticeState: Sendable, Equatable {
    public enum CheckStatus: Sendable, Equatable {
        case idle
        case checking
        case upToDate
        case updateAvailable(String)
        case failed
    }

    public var available: AvailableUpdate?
    public var dismissedVersion: String?
    public var notifiedVersion: String?
    public var lastChecked: Date?
    public var isChecking: Bool
    public var checkStatus: CheckStatus

    public init(
        available: AvailableUpdate? = nil,
        dismissedVersion: String? = nil,
        notifiedVersion: String? = nil,
        lastChecked: Date? = nil,
        isChecking: Bool = false,
        checkStatus: CheckStatus = .idle
    ) {
        self.available = available
        self.dismissedVersion = dismissedVersion
        self.notifiedVersion = notifiedVersion
        self.lastChecked = lastChecked
        self.isChecking = isChecking
        self.checkStatus = checkStatus
    }

    public var visibleUpdate: AvailableUpdate? {
        guard let available, available.version != dismissedVersion else { return nil }
        return available
    }

    public mutating func applyCheckResult(_ found: AvailableUpdate?, checkedAt: Date) -> AvailableUpdate? {
        isChecking = false
        lastChecked = checkedAt
        available = found
        guard let found else {
            checkStatus = .upToDate
            return nil
        }
        checkStatus = .updateAvailable(found.version)
        if notifiedVersion != found.version {
            notifiedVersion = found.version
            return found
        }
        return nil
    }

    public mutating func dismissCurrent() {
        guard let version = available?.version else { return }
        dismissedVersion = version
    }
}

public enum UpdateCheck {
    public static let enabledKey = "checkUpdates"
    public static let lastKey = "lastUpdateCheck"
    public static let dismissedVersionKey = "dismissedUpdateVersion"
    public static let notifiedVersionKey = "notifiedUpdateVersion"
    public static let interval: TimeInterval = ReleaseUpdateCheckCore.checkInterval
    public static let releases = ReleaseUpdateCheckCore.releasesAPIURL

    public static func components(_ version: String) -> [Int] {
        ReleaseUpdateCheckCore.components(version)
    }

    public static func isNewer(_ candidate: String, than current: String) -> Bool {
        ReleaseUpdateCheckCore.isNewer(candidate, than: current)
    }

    public static func due(last: Date?, now: Date) -> Bool {
        ReleaseUpdateCheckCore.isDue(last: last, now: now, interval: interval)
    }

    public static func parse(_ data: Data, current: String) -> AvailableUpdate? {
        ReleaseUpdateCheckCore.parseGitHubRelease(data, current: current).map(AvailableUpdate.init(release:))
    }

    public static func latest(current: String = HealthResponse.version, session: URLSession = .engine) async -> AvailableUpdate? {
        await ReleaseUpdateCheckCore.fetchLatest(current: current, timeout: 10, session: session, releasesURL: releases)
            .map(AvailableUpdate.init(release:))
    }
}
