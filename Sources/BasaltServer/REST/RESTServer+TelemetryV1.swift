import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

public actor TelemetryV1EventBuffer {
    private var nextSeq: UInt64 = 1
    private var ring: [RedactedActivityEvent] = []
    private let instanceID: String

    public init(instanceID: String = TelemetryV1Snapshot.makeBootInstanceID()) {
        self.instanceID = instanceID
    }

    public func record(kind: String, summary: String, at epoch: Double = Date().timeIntervalSince1970) {
        let event = RedactedActivityEvent(seq: nextSeq, epochSeconds: epoch, kind: kind, summary: summary)
        nextSeq &+= 1
        ring.append(event)
        if ring.count > TelemetryV1Snapshot.maxRingEvents {
            ring.removeFirst(ring.count - TelemetryV1Snapshot.maxRingEvents)
        }
    }

    public func snapshot(
        base: ServerTelemetrySnapshot,
        batchSampleAgeSeconds: Double? = nil,
        bstat: TelemetryBSTAT? = nil,
        pstat: [TelemetryPSTAT] = [],
        sampledAtEpoch: Double = Date().timeIntervalSince1970
    ) -> TelemetryV1Snapshot {
        let device = TelemetryV1DeviceSummary(
            id: "gpu0",
            name: base.gpuName,
            activeBytes: base.gpuActiveBytes,
            peakBytes: base.gpuPeakBytes
        )
        let quality = TelemetryQualityFlags(
            inference: .measured,
            batch: bstat == nil ? .unavailable : .measuredHostSpan,
            hardware: .measured,
            experts: base.experts == nil ? .unavailable : .measured
        )
        let gap = TelemetryV1Snapshot.detectSequenceGap(events: ring)
        var body = TelemetryV1Body(
            bstat: bstat,
            pstat: pstat,
            devices: [device]
        )
        body.activityEvents = ring
        body.activitySequenceGapDetected = gap
        return TelemetryV1Snapshot(
            instanceID: instanceID,
            sampledAtEpoch: sampledAtEpoch,
            quality: quality,
            batchSampleAgeSeconds: batchSampleAgeSeconds,
            body: body
        )
    }
}

extension RESTServer {
    func addTelemetryV1Route(
        to oai: RouterGroup<BasicRequestContext>,
        buffer: TelemetryV1EventBuffer
    ) {
        let orchestrator = self.orchestrator
        oai.get("/telemetry") { _, _ in
            let snap = await orchestrator.telemetrySnapshot()
            let v1 = await buffer.snapshot(base: snap)
            let data = (try? v1.boundedJSONData()) ?? Data("{}".utf8)
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
            )
        }
    }
}
