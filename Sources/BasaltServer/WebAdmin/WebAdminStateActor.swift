import BasaltCore
import Foundation

public actor WebAdminStateActor {
    public struct SettingsSnapshot: Codable, Sendable, Equatable {
        public let settings: WebAdminSettings
        public let revision: UInt64

        public init(settings: WebAdminSettings, revision: UInt64) {
            self.settings = settings
            self.revision = revision
        }
    }

    public struct ClearCacheResult: Codable, Sendable, Equatable {
        public let tier: String
        public let clearedAt: Double
        public let hotRAMUsedMB: Double
        public let coldSSDUsedMB: Double

        enum CodingKeys: String, CodingKey {
            case tier
            case clearedAt = "cleared_at"
            case hotRAMUsedMB = "hot_ram_used_mb"
            case coldSSDUsedMB = "cold_ssd_used_mb"
        }
    }

    private var settings: WebAdminSettings
    private var settingsRevision: UInt64 = 1
    private var heatmap = WebAdminHeatmapCore()
    private var activePrefills: [String: WebAdminPrefillProgress] = [:]
    private var benchmarks: [WebAdminBenchmarkReport] = []
    private var lastClearedTier: String?
    private var hotCacheOffsetMB: Double = 0
    private var coldCacheOffsetMB: Double = 0
    private var benchmarkCounter: UInt64 = 0
    nonisolated let benchmarkSession: String
    nonisolated let studioJobs: StudioJobRegistry
    nonisolated let auditJobs = AuditJobRegistry()
    nonisolated let studioRoot: URL

    public init(initialSettings: WebAdminSettings = WebAdminSettings()) {
        self.init(initialSettings: initialSettings, studioRoot: FileManager.default.homeDirectoryForCurrentUser.appending(component: ".basalt"))
    }

    init(initialSettings: WebAdminSettings = WebAdminSettings(), studioRoot: URL) {
        let session = UUID().uuidString
        self.benchmarkSession = session
        self.studioRoot = studioRoot
        self.studioJobs = StudioJobRegistry(sessionID: session, root: studioRoot)
        self.settings = initialSettings
    }

    nonisolated func distillationRuns(using host: any DistillationRunHost) -> DistillationRunRegistryActor {
        let staging = studioRoot.appending(component: "distillation-staging")
        let receipts = studioRoot.appending(component: "distillation-receipts")
        return DistillationRunRegistryActor(
            host: host,
            stagingRoot: staging,
            receiptStore: DistillationReceiptStore(directory: receipts)
        )
    }

    nonisolated func labsCampaigns(using host: any LabsCampaignHost) -> LabsCampaignStateActor {
        LabsCampaignStateActor(host: host)
    }

    public func currentSettings() -> SettingsSnapshot {
        SettingsSnapshot(settings: settings, revision: settingsRevision)
    }

    public func applySettings(_ candidate: WebAdminSettings) -> Result<SettingsSnapshot, WebAdminValidationFailure> {
        let errors = candidate.validate()
        guard errors.isEmpty else {
            return .failure(WebAdminValidationFailure(errors: errors))
        }
        settings = candidate
        settingsRevision &+= 1
        return .success(SettingsSnapshot(settings: settings, revision: settingsRevision))
    }

    public func recordUsage(_ event: WebAdminUsageEvent) -> Result<WebAdminHeatmapSummary, WebAdminValidationFailure> {
        let errors = event.validate()
        guard errors.isEmpty else {
            return .failure(WebAdminValidationFailure(errors: errors))
        }
        heatmap.record(event)
        let snapshot = heatmap.snapshot(range: .days365, now: Date(timeIntervalSince1970: event.timestamp))
        return .success(snapshot.summary)
    }

    public func heatmapSnapshot(range: WebAdminHeatmapRange, now: Date) -> WebAdminHeatmapResponse {
        heatmap.snapshot(range: range, now: now)
    }

    public func updatePrefill(_ progress: WebAdminPrefillProgress) {
        activePrefills[progress.id] = progress
    }

    public func removePrefill(id: String) {
        activePrefills.removeValue(forKey: id)
    }

    public func activePrefillList() -> [WebAdminPrefillProgress] {
        activePrefills.values.sorted { $0.id < $1.id }
    }

    public func clearCacheTier(
        _ tier: String,
        currentHotMB: Double,
        currentColdMB: Double,
        now: Date
    ) -> Result<ClearCacheResult, WebAdminValidationFailure> {
        switch tier {
        case "hot":
            hotCacheOffsetMB = max(0, currentHotMB)
        case "cold":
            coldCacheOffsetMB = max(0, currentColdMB)
        case "all":
            hotCacheOffsetMB = max(0, currentHotMB)
            coldCacheOffsetMB = max(0, currentColdMB)
        default:
            return .failure(WebAdminValidationFailure(errors: [
                WebAdminFieldError(field: "tier", message: "tier must be one of: hot, cold, all")
            ]))
        }
        lastClearedTier = tier
        return .success(ClearCacheResult(
            tier: tier,
            clearedAt: now.timeIntervalSince1970,
            hotRAMUsedMB: max(0, currentHotMB - hotCacheOffsetMB),
            coldSSDUsedMB: max(0, currentColdMB - coldCacheOffsetMB)
        ))
    }

    public func cacheOffsets() -> (hotOffsetMB: Double, coldOffsetMB: Double, lastClearedTier: String?) {
        (hotCacheOffsetMB, coldCacheOffsetMB, lastClearedTier)
    }

    public func nextBenchmarkId() -> String {
        benchmarkCounter &+= 1
        return "bench-\(benchmarkCounter)"
    }

    public func recordBenchmark(_ report: WebAdminBenchmarkReport) {
        benchmarks.append(report)
        if benchmarks.count > 50 {
            benchmarks.removeFirst(benchmarks.count - 50)
        }
    }

    public func recentBenchmarks() -> [WebAdminBenchmarkReport] {
        Array(benchmarks.reversed())
    }
}

public struct WebAdminValidationFailure: Error, Sendable, Equatable {
    public let errors: [WebAdminFieldError]

    public init(errors: [WebAdminFieldError]) {
        self.errors = errors
    }
}
