import Foundation

public enum TelemetryProvenanceQuality: String, Codable, Sendable, Equatable {
    case measuredHostSpan = "measured_host_span"
    case measured = "measured"
    case stale = "stale"
    case unavailable = "unavailable"
}

public struct TelemetryQualityFlags: Codable, Sendable, Equatable {
    public var inference: TelemetryProvenanceQuality
    public var batch: TelemetryProvenanceQuality
    public var hardware: TelemetryProvenanceQuality
    public var experts: TelemetryProvenanceQuality

    public init(
        inference: TelemetryProvenanceQuality = .measured,
        batch: TelemetryProvenanceQuality = .unavailable,
        hardware: TelemetryProvenanceQuality = .measured,
        experts: TelemetryProvenanceQuality = .unavailable
    ) {
        self.inference = inference
        self.batch = batch
        self.hardware = hardware
        self.experts = experts
    }
}

public struct TelemetryBSTAT: Codable, Sendable, Equatable {
    public let effectiveRows: Int
    public let verifyWindow: Int
    public let sampleAgeSeconds: Double

    public init(effectiveRows: Int, verifyWindow: Int, sampleAgeSeconds: Double) {
        self.effectiveRows = max(0, effectiveRows)
        self.verifyWindow = max(0, verifyWindow)
        self.sampleAgeSeconds = max(0, sampleAgeSeconds)
    }
}

public struct TelemetryPSTAT: Codable, Sendable, Equatable {
    public let stageName: String
    public let hostSpanSeconds: Double
    public let sampleAgeSeconds: Double

    public init(stageName: String, hostSpanSeconds: Double, sampleAgeSeconds: Double) {
        self.stageName = stageName
        self.hostSpanSeconds = max(0, hostSpanSeconds)
        self.sampleAgeSeconds = max(0, sampleAgeSeconds)
    }
}

public struct RedactedActivityEvent: Codable, Sendable, Equatable {
    public let seq: UInt64
    public let epochSeconds: Double
    public let kind: String
    public let summary: String

    public init(seq: UInt64, epochSeconds: Double, kind: String, summary: String) {
        self.seq = seq
        self.epochSeconds = epochSeconds
        self.kind = kind
        self.summary = summary
    }
}

public struct TelemetryV1DeviceSummary: Codable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let activeBytes: Int64
    public let peakBytes: Int64

    public init(id: String, name: String, activeBytes: Int64, peakBytes: Int64) {
        self.id = id
        self.name = name
        self.activeBytes = activeBytes
        self.peakBytes = peakBytes
    }
}

public struct TelemetryV1SlotSummary: Codable, Sendable, Equatable {
    public let slotIndex: Int
    public let active: Bool
    public let promptTokens: Int
    public let generatedTokens: Int

    public init(slotIndex: Int, active: Bool, promptTokens: Int, generatedTokens: Int) {
        self.slotIndex = slotIndex
        self.active = active
        self.promptTokens = promptTokens
        self.generatedTokens = generatedTokens
    }
}

public struct TelemetryV1RequestSummary: Codable, Sendable, Equatable {
    public let requestId: String
    public let phase: String
    public let elapsedSeconds: Double

    public init(requestId: String, phase: String, elapsedSeconds: Double) {
        self.requestId = requestId
        self.phase = phase
        self.elapsedSeconds = elapsedSeconds
    }
}

public struct TelemetryV1Body: Sendable, Equatable {
    public var bstat: TelemetryBSTAT?
    public var pstat: [TelemetryPSTAT]
    public var devices: [TelemetryV1DeviceSummary]
    public var slots: [TelemetryV1SlotSummary]
    public var requests: [TelemetryV1RequestSummary]
    public var activityEvents: [RedactedActivityEvent]
    public var activitySequenceGapDetected: Bool

    public init(
        bstat: TelemetryBSTAT? = nil,
        pstat: [TelemetryPSTAT] = [],
        devices: [TelemetryV1DeviceSummary] = [],
        slots: [TelemetryV1SlotSummary] = [],
        requests: [TelemetryV1RequestSummary] = []
    ) {
        self.bstat = bstat
        self.pstat = pstat
        self.devices = devices
        self.slots = slots
        self.requests = requests
        self.activityEvents = []
        self.activitySequenceGapDetected = false
    }
}

public struct TelemetryV1Snapshot: Codable, Sendable, Equatable {
    public static let maxJSONBytes = 2 * 1024 * 1024
    public static let maxDevices = 16
    public static let maxSlots = 64
    public static let maxRequests = 50
    public static let maxEvents = 32
    public static let maxRingEvents = 128
    public static let sampleStaleThresholdSeconds = 5.0

    public let schemaVersion: Int
    public let instanceID: String
    public let sampledAtEpoch: Double
    public let quality: TelemetryQualityFlags
    public let batchSampleAgeSeconds: Double?
    public let overviewSamplesMasked: Bool
    public let bstat: TelemetryBSTAT?
    public let pstat: [TelemetryPSTAT]
    public let devices: [TelemetryV1DeviceSummary]
    public let slots: [TelemetryV1SlotSummary]
    public let requests: [TelemetryV1RequestSummary]
    public let activityEvents: [RedactedActivityEvent]
    public let activitySequenceGapDetected: Bool

    public init(
        instanceID: String,
        sampledAtEpoch: Double = Date().timeIntervalSince1970,
        quality: TelemetryQualityFlags = TelemetryQualityFlags(),
        batchSampleAgeSeconds: Double? = nil,
        body: TelemetryV1Body = TelemetryV1Body()
    ) {
        self.schemaVersion = 1
        self.instanceID = instanceID
        self.sampledAtEpoch = sampledAtEpoch
        let age = batchSampleAgeSeconds ?? body.bstat?.sampleAgeSeconds
        let masked = age.map { $0 > Self.sampleStaleThresholdSeconds } ?? false
        var adjustedQuality = quality
        if masked {
            adjustedQuality.batch = .stale
        }
        self.quality = adjustedQuality
        self.batchSampleAgeSeconds = age
        self.overviewSamplesMasked = masked
        self.bstat = masked ? nil : body.bstat
        self.pstat = body.pstat.filter { $0.sampleAgeSeconds <= Self.sampleStaleThresholdSeconds }
        self.devices = Array(body.devices.prefix(Self.maxDevices))
        self.slots = Array(body.slots.prefix(Self.maxSlots))
        self.requests = Array(body.requests.prefix(Self.maxRequests))
        self.activityEvents = Array(body.activityEvents.suffix(Self.maxEvents))
        self.activitySequenceGapDetected = body.activitySequenceGapDetected
    }

    public static func makeBootInstanceID() -> String {
        UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
    }

    public static func detectSequenceGap(events: [RedactedActivityEvent]) -> Bool {
        guard events.count >= 2 else { return false }
        for idx in 1 ..< events.count {
            if events[idx].seq != events[idx - 1].seq &+ 1 {
                return true
            }
        }
        return false
    }

    public func boundedJSONData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(self)
        if data.count <= Self.maxJSONBytes {
            return data
        }
        var compactBody = TelemetryV1Body(
            bstat: bstat,
            pstat: Array(pstat.prefix(8)),
            devices: Array(devices.prefix(4)),
            slots: Array(slots.prefix(16)),
            requests: Array(requests.prefix(16))
        )
        compactBody.activityEvents = Array(activityEvents.suffix(8))
        compactBody.activitySequenceGapDetected = activitySequenceGapDetected
        let trimmed = TelemetryV1Snapshot(
            instanceID: instanceID,
            sampledAtEpoch: sampledAtEpoch,
            quality: quality,
            batchSampleAgeSeconds: batchSampleAgeSeconds,
            body: compactBody
        )
        return try encoder.encode(trimmed)
    }
}
