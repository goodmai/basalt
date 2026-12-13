import BasaltCore
import Foundation

public enum BinaryUnitFormatter {
    private static let kib: Double = 1_024
    private static let mib: Double = 1_024 * 1_024
    private static let gib: Double = 1_024 * 1_024 * 1_024
    private static let gbDecimal: Double = 1_000_000_000

    public static func gibibytes(_ bytes: Int64) -> String {
        let clamped = max(0, bytes)
        return String(format: "%.1f GiB", Double(clamped) / gib)
    }

    public static func decimalGigabytes(_ bytes: Int64) -> String {
        let clamped = max(0, bytes)
        return String(format: "%.1f GB", Double(clamped) / gbDecimal)
    }

    public static func mebibytes(_ bytes: Int64) -> String {
        let clamped = max(0, bytes)
        if Double(clamped) >= gib {
            return gibibytes(clamped)
        }
        if Double(clamped) >= mib {
            return String(format: "%.0f MiB", Double(clamped) / mib)
        }
        return String(format: "%.0f KiB", Double(clamped) / kib)
    }

    public static func memoryRatio(usedBytes: Int64, ceilingBytes: Int64) -> String {
        "\(gibibytes(usedBytes)) / \(gibibytes(ceilingBytes))"
    }
}

public struct PrefillRequestProgress: Identifiable, Sendable, Equatable {
    public let id: String
    public let promptTokens: Int
    public let processedTokens: Int
    public let tokensPerSecond: Double

    public init(id: String, promptTokens: Int, processedTokens: Int, tokensPerSecond: Double) {
        self.id = id
        self.promptTokens = max(1, promptTokens)
        self.processedTokens = min(max(0, processedTokens), max(1, promptTokens))
        self.tokensPerSecond = max(0, tokensPerSecond)
    }

    public var fraction: Double {
        Double(processedTokens) / Double(promptTokens)
    }

    public var percentText: String {
        String(format: "%3.0f%%", fraction * 100)
    }

    public var etaText: String {
        guard tokensPerSecond > 0.1 else { return "–" }
        let remaining = Double(max(0, promptTokens - processedTokens))
        let seconds = remaining / tokensPerSecond
        return seconds < 10 ? String(format: "%.1fs", seconds) : String(format: "%.0fs", seconds)
    }
}

public struct HardwareDiagnosticNotice: Sendable, Equatable {
    public let currentWiredLimitMB: Int
    public let recommendedWiredLimitMB: Int
    public let physicalRAMGB: Int

    public init(currentWiredLimitMB: Int, recommendedWiredLimitMB: Int, physicalRAMGB: Int) {
        self.currentWiredLimitMB = currentWiredLimitMB
        self.recommendedWiredLimitMB = recommendedWiredLimitMB
        self.physicalRAMGB = physicalRAMGB
    }

    public var sysctlCommand: String {
        "sudo sysctl iogpu.wired_limit_mb=\(recommendedWiredLimitMB)"
    }

    public static func evaluate(
        wiredLimitMB: Int?,
        physicalRAMGB: Int
    ) -> HardwareDiagnosticNotice? {
        guard let wiredLimitMB, wiredLimitMB > 0, physicalRAMGB >= 16 else { return nil }
        let physicalMB = physicalRAMGB * 1_024
        let recommendedMB = Int(Double(physicalMB) * 0.80)
        guard wiredLimitMB < Int(Double(physicalMB) * 0.70) else { return nil }
        return HardwareDiagnosticNotice(
            currentWiredLimitMB: wiredLimitMB,
            recommendedWiredLimitMB: recommendedMB,
            physicalRAMGB: physicalRAMGB
        )
    }
}

public struct TelemetryResourceLoad: Sendable, Equatable {
    public let gpuActiveBytes: Int64
    public let umaCeilingBytes: Int64
    public let gpuUtilizationPercent: Double
    public let cpuUtilizationPercent: Double

    public init(
        gpuActiveBytes: Int64 = 0,
        umaCeilingBytes: Int64 = 24 * 1_073_741_824,
        gpuUtilizationPercent: Double = 0,
        cpuUtilizationPercent: Double = 0
    ) {
        self.gpuActiveBytes = max(0, gpuActiveBytes)
        self.umaCeilingBytes = max(1, umaCeilingBytes)
        self.gpuUtilizationPercent = min(max(0, gpuUtilizationPercent), 100)
        self.cpuUtilizationPercent = min(max(0, cpuUtilizationPercent), 100)
    }
}

public struct AntiJitterTelemetrySample: Sendable, Equatable {
    public let tokensPerSecond: Double
    public let load: TelemetryResourceLoad
    public let prefillRequests: Int
    public let activeRequests: Int
    public let prefillProgress: [PrefillRequestProgress]
    public let diagnostic: HardwareDiagnosticNotice?

    public var gpuActiveBytes: Int64 { load.gpuActiveBytes }
    public var umaCeilingBytes: Int64 { load.umaCeilingBytes }
    public var gpuUtilizationPercent: Double { load.gpuUtilizationPercent }
    public var cpuUtilizationPercent: Double { load.cpuUtilizationPercent }

    public init(
        tokensPerSecond: Double = 0,
        load: TelemetryResourceLoad = TelemetryResourceLoad(),
        prefillRequests: Int = 0,
        activeRequests: Int = 0,
        prefillProgress: [PrefillRequestProgress] = [],
        diagnostic: HardwareDiagnosticNotice? = nil
    ) {
        self.tokensPerSecond = max(0, tokensPerSecond)
        self.load = load
        self.prefillRequests = max(0, prefillRequests)
        self.activeRequests = max(0, activeRequests)
        self.prefillProgress = prefillProgress
        self.diagnostic = diagnostic
    }

    public static func from(
        snapshot: ServerTelemetrySnapshot,
        wiredLimitMB: Int? = nil,
        prefillProgress: [PrefillRequestProgress] = []
    ) -> AntiJitterTelemetrySample {
        let totalBytes = Int64(max(1, snapshot.totalRAMGB)) * 1_073_741_824
        let ceiling = wiredLimitMB.map { Int64($0) * 1_048_576 } ?? totalBytes
        let gpuPct = min(100, (Double(max(0, snapshot.gpuActiveBytes)) / Double(max(1, ceiling))) * 100)
        let usedRAM = max(0, Double(snapshot.totalRAMGB) - snapshot.availableRAMGB)
        let cpuPct = snapshot.totalRAMGB > 0 ? min(100, (usedRAM / Double(snapshot.totalRAMGB)) * 100) : 0
        let notice = HardwareDiagnosticNotice.evaluate(wiredLimitMB: wiredLimitMB, physicalRAMGB: snapshot.totalRAMGB)
        return AntiJitterTelemetrySample(
            tokensPerSecond: snapshot.tokensPerSecond,
            load: TelemetryResourceLoad(
                gpuActiveBytes: snapshot.gpuActiveBytes,
                umaCeilingBytes: ceiling,
                gpuUtilizationPercent: gpuPct,
                cpuUtilizationPercent: cpuPct
            ),
            prefillRequests: prefillProgress.count,
            activeRequests: snapshot.activeRequests,
            prefillProgress: prefillProgress,
            diagnostic: notice
        )
    }

    public var formattedTokensPerSecond: String {
        String(format: "%5.1f t/s", min(tokensPerSecond, 999.9))
    }

    public var formattedGPUPercent: String {
        String(format: "%3.0f%%", gpuUtilizationPercent)
    }

    public var formattedCPUPercent: String {
        String(format: "%3.0f%%", cpuUtilizationPercent)
    }

    public var badgeSummary: String {
        "\(prefillRequests) PP · \(activeRequests) req"
    }

    public var memoryFraction: Double {
        min(1, max(0, Double(gpuActiveBytes) / Double(umaCeilingBytes)))
    }
}

public struct TelemetryDebouncer: Sendable, Equatable {
    public let minIntervalSeconds: TimeInterval
    public let smoothingAlpha: Double
    public let tpsHysteresis: Double
    public private(set) var lastPublishedAt: Date?
    public private(set) var displayed: AntiJitterTelemetrySample?

    public init(
        minIntervalSeconds: TimeInterval = 0.5,
        smoothingAlpha: Double = 0.35,
        tpsHysteresis: Double = 0.4
    ) {
        self.minIntervalSeconds = max(0, minIntervalSeconds)
        self.smoothingAlpha = min(max(0.05, smoothingAlpha), 1.0)
        self.tpsHysteresis = max(0, tpsHysteresis)
    }

    public mutating func ingest(_ sample: AntiJitterTelemetrySample, at now: Date) -> AntiJitterTelemetrySample {
        guard let previous = displayed, let lastTime = lastPublishedAt else {
            displayed = sample
            lastPublishedAt = now
            return sample
        }
        if now.timeIntervalSince(lastTime) < minIntervalSeconds,
           sample.activeRequests == previous.activeRequests,
           sample.prefillRequests == previous.prefillRequests {
            return previous
        }
        let smoothedTps = previous.tokensPerSecond + smoothingAlpha * (sample.tokensPerSecond - previous.tokensPerSecond)
        let finalTps = abs(smoothedTps - previous.tokensPerSecond) < tpsHysteresis ? previous.tokensPerSecond : smoothedTps
        let merged = AntiJitterTelemetrySample(
            tokensPerSecond: finalTps,
            load: sample.load,
            prefillRequests: sample.prefillRequests,
            activeRequests: sample.activeRequests,
            prefillProgress: sample.prefillProgress,
            diagnostic: sample.diagnostic
        )
        displayed = merged
        lastPublishedAt = now
        return merged
    }
}

public struct TelemetryPollGate: Sendable, Equatable {
    public var isPopoverVisible = false
    public var hasAuthenticatedEndpoint = false

    public init(isPopoverVisible: Bool = false, hasAuthenticatedEndpoint: Bool = false) {
        self.isPopoverVisible = isPopoverVisible
        self.hasAuthenticatedEndpoint = hasAuthenticatedEndpoint
    }

    public var shouldPoll: Bool {
        isPopoverVisible && hasAuthenticatedEndpoint
    }
}
