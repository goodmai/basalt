import Foundation

public enum WebAdminHeatmapRange: String, Codable, Sendable, CaseIterable, Equatable {
    case today
    case yesterday
    case days7 = "7d"
    case days30 = "30d"
    case days90 = "90d"
    case days365 = "365d"

    public var dayCount: Int {
        switch self {
        case .today, .yesterday: 1
        case .days7: 7
        case .days30: 30
        case .days90: 90
        case .days365: 365
        }
    }
}

public struct WebAdminUsageEvent: Codable, Sendable, Equatable {
    public let timestamp: Double
    public let promptTokens: Int
    public let completionTokens: Int
    public let cachedTokens: Int
    public let durationSeconds: Double

    public init(
        timestamp: Double,
        promptTokens: Int,
        completionTokens: Int,
        cachedTokens: Int,
        durationSeconds: Double
    ) {
        self.timestamp = timestamp
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.cachedTokens = cachedTokens
        self.durationSeconds = durationSeconds
    }

    public func validate() -> [WebAdminFieldError] {
        var errors: [WebAdminFieldError] = []
        if !timestamp.isFinite || timestamp < 0 {
            errors.append(WebAdminFieldError(field: "timestamp", message: "timestamp must be a finite non-negative epoch"))
        }
        if promptTokens < 0 || promptTokens > 10_000_000 {
            errors.append(WebAdminFieldError(field: "prompt_tokens", message: "prompt_tokens must be in 0...10000000"))
        }
        if completionTokens < 0 || completionTokens > 10_000_000 {
            errors.append(WebAdminFieldError(field: "completion_tokens", message: "completion_tokens must be in 0...10000000"))
        }
        if cachedTokens < 0 || cachedTokens > promptTokens {
            errors.append(WebAdminFieldError(field: "cached_tokens", message: "cached_tokens must be in 0...prompt_tokens"))
        }
        if !durationSeconds.isFinite || durationSeconds < 0 || durationSeconds > 86_400 {
            errors.append(WebAdminFieldError(field: "duration_seconds", message: "duration_seconds must be in 0...86400"))
        }
        return errors
    }

    enum CodingKeys: String, CodingKey {
        case timestamp
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case cachedTokens = "cached_tokens"
        case durationSeconds = "duration_seconds"
    }
}

public struct WebAdminDailyBucket: Codable, Sendable, Equatable {
    public let date: String
    public let requests: Int
    public let promptTokens: Int
    public let completionTokens: Int
    public let cachedTokens: Int
    public let weightedTPS: Double
    public let intensityLevel: Int

    enum CodingKeys: String, CodingKey {
        case date
        case requests
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case cachedTokens = "cached_tokens"
        case weightedTPS = "weighted_tps"
        case intensityLevel = "intensity_level"
    }
}

public struct WebAdminHourlyCell: Codable, Sendable, Equatable {
    public let weekday: Int
    public let hour: Int
    public let requests: Int
    public let tokens: Int
    public let intensityLevel: Int

    enum CodingKeys: String, CodingKey {
        case weekday
        case hour
        case requests
        case tokens
        case intensityLevel = "intensity_level"
    }
}

public struct WebAdminHeatmapSummary: Codable, Sendable, Equatable {
    public let range: String
    public let totalRequests: Int
    public let totalTokens: Int
    public let promptTokens: Int
    public let completionTokens: Int
    public let cachedTokens: Int
    public let cacheEfficiencyPercent: Double
    public let weightedTPS: Double

    enum CodingKeys: String, CodingKey {
        case range
        case totalRequests = "total_requests"
        case totalTokens = "total_tokens"
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case cachedTokens = "cached_tokens"
        case cacheEfficiencyPercent = "cache_efficiency_pct"
        case weightedTPS = "weighted_tps"
    }
}

public struct WebAdminHeatmapResponse: Codable, Sendable, Equatable {
    public let privacyNotice: String
    public let days: [WebAdminDailyBucket]
    public let hourly: [WebAdminHourlyCell]
    public let summary: WebAdminHeatmapSummary

    enum CodingKeys: String, CodingKey {
        case privacyNotice = "privacy_notice"
        case days
        case hourly
        case summary
    }
}

public struct WebAdminHeatmapCore: Sendable, Equatable {
    private struct Aggregate: Sendable, Equatable {
        var requests: Int = 0
        var promptTokens: Int = 0
        var completionTokens: Int = 0
        var cachedTokens: Int = 0
        var durationSeconds: Double = 0
    }

    private struct HourKey: Hashable, Sendable {
        let dayOrdinal: Int
        let weekday: Int
        let hour: Int
    }

    private var daily: [Int: Aggregate] = [:]
    private var hourly: [HourKey: Aggregate] = [:]
    private static let secondsPerDay = 86_400

    public init() {}

    public mutating func record(_ event: WebAdminUsageEvent) {
        let ordinal = Self.dayOrdinal(forEpoch: event.timestamp)
        var agg = daily[ordinal] ?? Aggregate()
        agg.requests += 1
        agg.promptTokens += event.promptTokens
        agg.completionTokens += event.completionTokens
        agg.cachedTokens += event.cachedTokens
        agg.durationSeconds += event.durationSeconds
        daily[ordinal] = agg

        let (weekday, hour) = Self.utcWeekdayAndHour(forEpoch: event.timestamp)
        let hKey = HourKey(dayOrdinal: ordinal, weekday: weekday, hour: hour)
        var hAgg = hourly[hKey] ?? Aggregate()
        hAgg.requests += 1
        hAgg.promptTokens += event.promptTokens
        hAgg.completionTokens += event.completionTokens
        hAgg.cachedTokens += event.cachedTokens
        hAgg.durationSeconds += event.durationSeconds
        hourly[hKey] = hAgg

        pruneOlderThan(cutoffOrdinal: ordinal - 400)
    }

    public func snapshot(range: WebAdminHeatmapRange, now: Date) -> WebAdminHeatmapResponse {
        let todayOrdinal = Self.dayOrdinal(forEpoch: now.timeIntervalSince1970)
        let (windowStart, windowEnd) = Self.windowBounds(range: range, todayOrdinal: todayOrdinal)
        let fullStart = todayOrdinal - 364
        let dayOrdinals = Array(fullStart ... todayOrdinal)
        let maxDailyTokens = max(1, dayOrdinals.compactMap { daily[$0] }.map { $0.promptTokens + $0.completionTokens }.max() ?? 1)

        let days: [WebAdminDailyBucket] = dayOrdinals.map { ordinal in
            let agg = daily[ordinal] ?? Aggregate()
            let totalTok = agg.promptTokens + agg.completionTokens
            let tps = agg.durationSeconds > 0 ? Double(agg.completionTokens) / agg.durationSeconds : 0
            return WebAdminDailyBucket(
                date: Self.isoDate(forOrdinal: ordinal),
                requests: agg.requests,
                promptTokens: agg.promptTokens,
                completionTokens: agg.completionTokens,
                cachedTokens: agg.cachedTokens,
                weightedTPS: Self.round2(tps),
                intensityLevel: Self.intensity(tokens: totalTok, maxTokens: maxDailyTokens)
            )
        }

        let summary = buildSummary(range: range, start: windowStart, end: windowEnd)
        let hourlyCells = buildHourlyMatrix(start: windowStart, end: windowEnd)
        return WebAdminHeatmapResponse(
            privacyNotice: "local-aggregates-only: zero prompts, zero responses, zero PII",
            days: days,
            hourly: hourlyCells,
            summary: summary
        )
    }

    private func buildSummary(range: WebAdminHeatmapRange, start: Int, end: Int) -> WebAdminHeatmapSummary {
        var totalReq = 0
        var totalPrompt = 0
        var totalCompletion = 0
        var totalCached = 0
        var totalDuration = 0.0
        for ordinal in start ... end {
            guard let agg = daily[ordinal] else { continue }
            totalReq += agg.requests
            totalPrompt += agg.promptTokens
            totalCompletion += agg.completionTokens
            totalCached += agg.cachedTokens
            totalDuration += agg.durationSeconds
        }
        let cachePct = totalPrompt > 0 ? (Double(totalCached) / Double(totalPrompt)) * 100.0 : 0.0
        let weightedTPS = totalDuration > 0 ? Double(totalCompletion) / totalDuration : 0.0
        return WebAdminHeatmapSummary(
            range: range.rawValue,
            totalRequests: totalReq,
            totalTokens: totalPrompt + totalCompletion,
            promptTokens: totalPrompt,
            completionTokens: totalCompletion,
            cachedTokens: totalCached,
            cacheEfficiencyPercent: Self.round2(cachePct),
            weightedTPS: Self.round2(weightedTPS)
        )
    }

    private func buildHourlyMatrix(start: Int, end: Int) -> [WebAdminHourlyCell] {
        var grid = Array(repeating: (requests: 0, tokens: 0), count: 7 * 24)
        for (key, agg) in hourly where key.dayOrdinal >= start && key.dayOrdinal <= end {
            let idx = key.weekday * 24 + key.hour
            grid[idx].requests += agg.requests
            grid[idx].tokens += agg.promptTokens + agg.completionTokens
        }
        let maxTokens = max(1, grid.map(\.tokens).max() ?? 1)
        var cells: [WebAdminHourlyCell] = []
        cells.reserveCapacity(7 * 24)
        for day in 0 ..< 7 {
            for hour in 0 ..< 24 {
                let cell = grid[day * 24 + hour]
                cells.append(WebAdminHourlyCell(
                    weekday: day,
                    hour: hour,
                    requests: cell.requests,
                    tokens: cell.tokens,
                    intensityLevel: Self.intensity(tokens: cell.tokens, maxTokens: maxTokens)
                ))
            }
        }
        return cells
    }

    private mutating func pruneOlderThan(cutoffOrdinal: Int) {
        if daily.count > 420 {
            daily = daily.filter { $0.key >= cutoffOrdinal }
        }
        if hourly.count > 10_000 {
            hourly = hourly.filter { $0.key.dayOrdinal >= cutoffOrdinal }
        }
    }

    private static func windowBounds(range: WebAdminHeatmapRange, todayOrdinal: Int) -> (Int, Int) {
        switch range {
        case .today: (todayOrdinal, todayOrdinal)
        case .yesterday: (todayOrdinal - 1, todayOrdinal - 1)
        case .days7: (todayOrdinal - 6, todayOrdinal)
        case .days30: (todayOrdinal - 29, todayOrdinal)
        case .days90: (todayOrdinal - 89, todayOrdinal)
        case .days365: (todayOrdinal - 364, todayOrdinal)
        }
    }

    private static func intensity(tokens: Int, maxTokens: Int) -> Int {
        guard tokens > 0 else { return 0 }
        let ratio = Double(tokens) / Double(max(1, maxTokens))
        if ratio < 0.25 { return 1 }
        if ratio < 0.50 { return 2 }
        if ratio < 0.75 { return 3 }
        return 4
    }

    private static func round2(_ value: Double) -> Double {
        guard value.isFinite else { return 0 }
        return (value * 100.0).rounded() / 100.0
    }

    static func dayOrdinal(forEpoch seconds: Double) -> Int {
        Int(floor(seconds / Double(secondsPerDay)))
    }

    private static func utcWeekdayAndHour(forEpoch seconds: Double) -> (Int, Int) {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0) ?? .gmt
        let date = Date(timeIntervalSince1970: seconds)
        let weekday = max(0, min(6, calendar.component(.weekday, from: date) - 1))
        let hour = max(0, min(23, calendar.component(.hour, from: date)))
        return (weekday, hour)
    }

    private static func isoDate(forOrdinal ordinal: Int) -> String {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0) ?? .gmt
        let date = Date(timeIntervalSince1970: Double(ordinal * secondsPerDay))
        let comps = calendar.dateComponents([.year, .month, .day], from: date)
        return String(format: "%04d-%02d-%02d", comps.year ?? 1970, comps.month ?? 1, comps.day ?? 1)
    }
}
