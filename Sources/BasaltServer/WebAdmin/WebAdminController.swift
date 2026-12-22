import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

struct WebAdminController: Sendable {
    static let bodyLimit = 256 * 1024

    private static let forbiddenPIIKeys: Set<String> = [
        "prompt", "prompts", "response", "responses", "message", "messages", "content", "user", "email", "ip"
    ]

    let orchestrator: any ModelOrchestrating
    let readModel: ReadModelSource
    let state: WebAdminStateActor
    let hardwareProbe: @Sendable () -> WebAdminHardwareSnapshot
    let clock: @Sendable () -> Date

    init(
        orchestrator: any ModelOrchestrating,
        readModel: ReadModelSource,
        state: WebAdminStateActor = WebAdminStateActor(),
        hardwareProbe: @escaping @Sendable () -> WebAdminHardwareSnapshot = WebAdminHardwareProbe.live,
        clock: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.orchestrator = orchestrator
        self.readModel = readModel
        self.state = state
        self.hardwareProbe = hardwareProbe
        self.clock = clock
    }

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("") { _, _ in Self.textResponse(WebAdminAssets.dashboardHTML, contentType: "text/html; charset=utf-8", cacheControl: "no-store") }
        group.get("/chat") { _, _ in Self.textResponse(WebAdminAssets.chatHTML, contentType: "text/html; charset=utf-8", cacheControl: "no-store") }
        group.get("/assets/admin.css") { _, _ in Self.textResponse(WebAdminAssets.stylesheetCSS, contentType: "text/css; charset=utf-8", cacheControl: "public, max-age=3600") }
        group.get("/assets/admin.js") { _, _ in Self.textResponse(WebAdminAssets.dashboardJS, contentType: "application/javascript; charset=utf-8", cacheControl: "public, max-age=3600") }
        group.get("/assets/chat.js") { _, _ in Self.textResponse(WebAdminAssets.chatJS, contentType: "application/javascript; charset=utf-8", cacheControl: "public, max-age=3600") }
        group.get("/assets/i18n.json") { _, _ in try Self.jsonResponse(.ok, WebAdminI18n.payload(), cacheControl: "public, max-age=3600") }

        let api = group.group("/api")
        api.get("/overview", use: overview)
        api.get("/heatmap", use: heatmap)
        api.post("/heatmap/record", use: recordHeatmap)
        api.get("/settings", use: getSettings)
        api.put("/settings", use: putSettings)
        api.post("/cache/clear", use: clearCache)
        api.post("/benchmarks/run", use: runBenchmark)
        api.get("/benchmarks", use: listBenchmarks)
        api.post("/studio/validate", use: validateStudio)
        api.get("/labs/campaigns", use: listLabsCampaigns)
        api.get("/i18n") { _, _ in try Self.jsonResponse(.ok, WebAdminI18n.payload(), cacheControl: "no-store") }
    }

    @Sendable
    func overview(request: Request, context: BasicRequestContext) async throws -> Response {
        let modelSnapshot = await readModel.snapshot()
        let telemetry = modelSnapshot.telemetry
        let settingsSnap = await state.currentSettings()
        let hardware = hardwareProbe()
        let prefills = await state.activePrefillList()
        let offsets = await state.cacheOffsets()

        let cachedTokens = telemetry.cache?.cachedTokens ?? 0
        let cacheHitPct = (telemetry.cache?.hitRatio ?? 0.0) * 100.0
        let rawHotMB = Double(telemetry.cache?.cachedBytes ?? 0) / (1024.0 * 1024.0)
        let rawColdMB = Double(telemetry.cache?.tiered?.l2Bytes ?? 0) / (1024.0 * 1024.0)

        let payload = WebAdminOverviewResponse(
            version: HealthResponse.version,
            currentModelId: modelSnapshot.model.id,
            modelLoaded: modelSnapshot.model.loaded,
            tokensPerSecond: telemetry.tokensPerSecond,
            timeToFirstTokenMs: telemetry.timeToFirstToken * 1000.0,
            activeRequests: telemetry.activeRequests,
            totalRequests: telemetry.totalRequests,
            totalTokens: telemetry.totalTokensGenerated,
            cachedTokens: cachedTokens,
            cacheEfficiencyPercent: ((cacheHitPct * 100.0).rounded() / 100.0),
            uma: WebAdminUMATelemetry(hardware: hardware, gpuActiveBytes: telemetry.gpuActiveBytes, modelRAMMB: telemetry.modelRAMMB),
            nativeKernelStatus: WebAdminNativeKernelStatus(hardware: hardware, preferFusedKernels: settingsSnap.settings.preferFusedKernels),
            activePrefills: prefills,
            cacheTiers: WebAdminCacheTierStatus(
                hotRAMLimitMB: settingsSnap.settings.hotRAMLimitMB,
                hotRAMUsedMB: max(0, rawHotMB - offsets.hotOffsetMB),
                coldSSDLimitMB: settingsSnap.settings.coldSSDLimitMB,
                coldSSDUsedMB: max(0, rawColdMB - offsets.coldOffsetMB),
                cachedTokens: cachedTokens,
                cacheEfficiencyPercent: ((cacheHitPct * 100.0).rounded() / 100.0),
                lastClearedTier: offsets.lastClearedTier
            ),
            settings: settingsSnap.settings,
            settingsRevision: settingsSnap.revision
        )
        return try Self.jsonResponse(.ok, payload, cacheControl: "no-store")
    }

    @Sendable
    func heatmap(request: Request, context: BasicRequestContext) async throws -> Response {
        let rangeParam = request.uri.queryParameters.get("range").map { String($0) } ?? WebAdminHeatmapRange.days365.rawValue
        guard let range = WebAdminHeatmapRange(rawValue: rangeParam) else {
            return try Self.validationErrorResponse(
                message: "Invalid heatmap range '\(rangeParam)'.",
                errors: [WebAdminFieldError(field: "range", message: "must be one of: today, yesterday, 7d, 30d, 90d, 365d")]
            )
        }
        let snapshot = await state.heatmapSnapshot(range: range, now: clock())
        return try Self.jsonResponse(.ok, snapshot, cacheControl: "no-store")
    }

    @Sendable
    func recordHeatmap(request: Request, context: BasicRequestContext) async throws -> Response {
        let data: Data
        do {
            data = try await Self.collectJSONBody(request)
        } catch let failure as WebAdminBodyFailure {
            return failure.response(path: "/admin/api/heatmap/record")
        }
        if let piiError = Self.rejectForbiddenPIIKeys(in: data) {
            return try Self.validationErrorResponse(message: "Privacy policy violation.", errors: [piiError])
        }
        let event: WebAdminUsageEvent
        do {
            event = try JSONDecoder().decode(WebAdminUsageEvent.self, from: data)
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: "Invalid usage event JSON.", path: "/admin/api/heatmap/record")
        }
        switch await state.recordUsage(event) {
        case .success(let summary):
            return try Self.jsonResponse(.ok, summary, cacheControl: "no-store")
        case .failure(let failure):
            return try Self.validationErrorResponse(message: "Invalid usage event.", errors: failure.errors)
        }
    }

    @Sendable
    func getSettings(request: Request, context: BasicRequestContext) async throws -> Response {
        let snap = await state.currentSettings()
        return try Self.jsonResponse(.ok, snap, cacheControl: "no-store")
    }

    @Sendable
    func putSettings(request: Request, context: BasicRequestContext) async throws -> Response {
        guard RequestGuardMiddleware.has(.applicationJson, request) else {
            return ProviderErrorResponse.response(status: .unsupportedMediaType, message: "Content-Type must be application/json.", path: "/admin/api/settings")
        }
        let data: Data
        do {
            data = try await Self.collectJSONBody(request)
        } catch let failure as WebAdminBodyFailure {
            return failure.response(path: "/admin/api/settings")
        }
        let candidate: WebAdminSettings
        do {
            candidate = try JSONDecoder().decode(WebAdminSettings.self, from: data)
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: "Invalid settings JSON payload.", path: "/admin/api/settings")
        }
        switch await state.applySettings(candidate) {
        case .success(let updated):
            return try Self.jsonResponse(.ok, updated, cacheControl: "no-store")
        case .failure(let failure):
            return try Self.validationErrorResponse(message: "Settings validation failed; live state unchanged.", errors: failure.errors)
        }
    }

    @Sendable
    func clearCache(request: Request, context: BasicRequestContext) async throws -> Response {
        let data: Data
        do {
            data = try await Self.collectJSONBody(request)
        } catch let failure as WebAdminBodyFailure {
            return failure.response(path: "/admin/api/cache/clear")
        }
        let payload: WebAdminClearCacheRequest
        do {
            payload = try JSONDecoder().decode(WebAdminClearCacheRequest.self, from: data)
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: "Invalid cache clear request JSON.", path: "/admin/api/cache/clear")
        }
        let telemetry = await orchestrator.telemetrySnapshot()
        let rawHotMB = Double(telemetry.cache?.cachedBytes ?? 0) / (1024.0 * 1024.0)
        let rawColdMB = Double(telemetry.cache?.tiered?.l2Bytes ?? 0) / (1024.0 * 1024.0)
        switch await state.clearCacheTier(payload.tier, currentHotMB: rawHotMB, currentColdMB: rawColdMB, now: clock()) {
        case .success(let result):
            return try Self.jsonResponse(.ok, result, cacheControl: "no-store")
        case .failure(let failure):
            return try Self.validationErrorResponse(message: "Invalid cache tier.", errors: failure.errors)
        }
    }

    @Sendable
    func listBenchmarks(request: Request, context: BasicRequestContext) async throws -> Response {
        struct BenchList: Codable, Sendable {
            let session: String
            let runs: [WebAdminBenchmarkReport]
            let comparison: BenchmarkHistory.Comparison?
        }
        let runs = await state.recentBenchmarks()
        let session = state.benchmarkSession
        let query = request.uri.queryParameters
        var comparison: BenchmarkHistory.Comparison?
        if query.get("session").map({ String($0) }) == session,
           let first = query.get("baseline"), let second = query.get("candidate"), first != second,
           let baseline = runs.first(where: { $0.id == first }),
           let candidate = runs.first(where: { $0.id == second }) {
            comparison = baseline.compare(to: candidate, among: runs)
        }
        let result = BenchList(session: session, runs: runs, comparison: comparison)
        return try Self.jsonResponse(.ok, result, cacheControl: "no-store")
    }
}

extension WebAdminController {
    private struct ValidationErrorEnvelope: Codable, Sendable {
        let error: String
        let fieldErrors: [WebAdminFieldError]

        enum CodingKeys: String, CodingKey {
            case error
            case fieldErrors = "field_errors"
        }
    }

    enum WebAdminBodyFailure: Error {
        case tooLarge

        func response(path: String) -> Response {
            ProviderErrorResponse.response(status: .contentTooLarge, message: "Request body too large.", path: path)
        }
    }

    static func collectJSONBody(_ request: Request) async throws -> Data {
        do {
            let buffer = try await request.body.collect(upTo: Self.bodyLimit)
            return Data(buffer.readableBytesView)
        } catch let httpError as any HTTPResponseError where httpError.status == .contentTooLarge {
            throw WebAdminBodyFailure.tooLarge
        }
    }

    static func rejectForbiddenPIIKeys(in data: Data) -> WebAdminFieldError? {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        for key in object.keys.sorted() where forbiddenPIIKeys.contains(key.lowercased()) {
            return WebAdminFieldError(field: key, message: "privacy policy forbids storing prompt, response, or PII fields")
        }
        return nil
    }

    static func textResponse(_ body: String, contentType: String, cacheControl: String) -> Response {
        var buffer = ByteBuffer()
        buffer.writeString(body)
        return Response(
            status: .ok,
            headers: [.contentType: contentType, .cacheControl: cacheControl],
            body: ResponseBody(byteBuffer: buffer)
        )
    }

    static func encodedJSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return try encoder.encode(value)
    }

    static func jsonResponse<T: Encodable>(
        _ status: HTTPResponse.Status,
        _ value: T,
        cacheControl: String
    ) throws -> Response {
        let data = try encodedJSON(value)
        return Response(
            status: status,
            headers: [.contentType: "application/json; charset=utf-8", .cacheControl: cacheControl],
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
        )
    }

    static func validationErrorResponse(message: String, errors: [WebAdminFieldError]) throws -> Response {
        try jsonResponse(.badRequest, ValidationErrorEnvelope(error: message, fieldErrors: errors), cacheControl: "no-store")
    }
}
