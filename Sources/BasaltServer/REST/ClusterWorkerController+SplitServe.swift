import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

public actor SplitServeRouter {
    private let config: SplitServeConfig
    private var metrics = SplitServeMetrics()
    private var handovers: [String: SessionHandoverEnvelope] = [:]

    public init(config: SplitServeConfig) {
        self.config = config
    }

    public func currentMetrics() -> SplitServeMetrics {
        metrics
    }

    public func routeDecision(uncachedPromptTokens: Int) -> SplitServeRouteDecision {
        SplitServePlanner.decideRoute(config: config, uncachedPromptTokens: uncachedPromptTokens)
    }

    public func saveHandover(
        _ envelope: SessionHandoverEnvelope,
        expectedFingerprint: SessionHandoverFingerprint
    ) throws(BasaltError) {
        guard envelope.fingerprint.isCompatible(with: expectedFingerprint) else {
            metrics.recordFallback()
            throw .invalidRequestStructure(details: "split_serve handover fingerprint mismatch")
        }
        let started = ContinuousClock.now
        handovers[envelope.sessionId] = envelope
        let elapsed = (ContinuousClock.now - started) / .seconds(1)
        metrics.recordHandover(
            bytes: Int64(envelope.statePayload.count),
            saveS: elapsed,
            restoreS: 0
        )
    }

    public func restoreHandover(
        sessionId: String,
        expectedFingerprint: SessionHandoverFingerprint
    ) -> SessionHandoverEnvelope? {
        let started = ContinuousClock.now
        guard let envelope = handovers.removeValue(forKey: sessionId),
              envelope.fingerprint.isCompatible(with: expectedFingerprint) else {
            metrics.recordFallback()
            return nil
        }
        let elapsed = (ContinuousClock.now - started) / .seconds(1)
        metrics.restoreSeconds += max(0, elapsed)
        return envelope
    }

    public func recordInPlace() {
        metrics.recordInPlace()
    }

    public func recordFallback() {
        metrics.recordFallback()
    }
}

extension ClusterWorkerController {
    package static func addSplitServeRoutes(
        to cluster: RouterGroup<BasicRequestContext>,
        router splitRouter: SplitServeRouter,
        expectedFingerprint: @escaping @Sendable () -> SessionHandoverFingerprint
    ) {
        cluster.post("/prefill-save") { request, _ in
            await handlePrefillSave(
                request: request,
                splitRouter: splitRouter,
                expectedFingerprint: expectedFingerprint()
            )
        }
        cluster.post("/restore-decode") { request, _ in
            await handleRestoreDecode(
                request: request,
                splitRouter: splitRouter,
                expectedFingerprint: expectedFingerprint()
            )
        }
        cluster.get("/split-serve/metrics") { _, _ in
            let stats = await splitRouter.currentMetrics()
            let data = (try? JSONEncoder().encode(stats)) ?? Data()
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
            )
        }
    }

    private static func handlePrefillSave(
        request: Request,
        splitRouter: SplitServeRouter,
        expectedFingerprint: SessionHandoverFingerprint
    ) async -> Response {
        guard let buffer = try? await request.body.collect(upTo: 32 * 1024 * 1024),
              let envelope = try? JSONDecoder().decode(SessionHandoverEnvelope.self, from: Data(buffer: buffer)) else {
            return Response(status: .badRequest)
        }
        do {
            try await splitRouter.saveHandover(envelope, expectedFingerprint: expectedFingerprint)
            let payload = ["status": "saved", "session_id": envelope.sessionId]
            let data = (try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])) ?? Data()
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
            )
        } catch {
            return Response(status: .conflict)
        }
    }

    private static func handleRestoreDecode(
        request: Request,
        splitRouter: SplitServeRouter,
        expectedFingerprint: SessionHandoverFingerprint
    ) async -> Response {
        guard let buffer = try? await request.body.collect(upTo: 64 * 1024),
              let body = try? JSONSerialization.jsonObject(with: Data(buffer: buffer)) as? [String: Any],
              let sessionId = body["session_id"] as? String else {
            return Response(status: .badRequest)
        }
        guard let envelope = await splitRouter.restoreHandover(
            sessionId: sessionId,
            expectedFingerprint: expectedFingerprint
        ) else {
            let fallback = ["status": "fallback", "session_id": sessionId]
            let data = (try? JSONSerialization.data(withJSONObject: fallback, options: [.sortedKeys])) ?? Data()
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
            )
        }
        let data = (try? JSONEncoder().encode(envelope)) ?? Data()
        return Response(
            status: .ok,
            headers: [.contentType: "application/json"],
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
        )
    }
}
