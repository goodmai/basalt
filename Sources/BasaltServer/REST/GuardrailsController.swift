import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct AldersonGuardrailControl: Sendable {
    package typealias ScoreHandler = @Sendable (AldersonValidatedEvent) async throws(BasaltError) -> AldersonScoreResult
    package typealias BatchHandler = @Sendable ([AldersonValidatedEvent]) async throws(BasaltError) -> [AldersonScoreResult]

    package let score: ScoreHandler
    package let scoreBatch: BatchHandler

    package init(score: @escaping ScoreHandler, scoreBatch: BatchHandler? = nil) {
        self.score = score
        if let scoreBatch {
            self.scoreBatch = scoreBatch
        } else {
            self.scoreBatch = { events throws(BasaltError) in
                var results: [AldersonScoreResult] = []
                results.reserveCapacity(events.count)
                for event in events {
                    results.append(try await score(event))
                }
                return results
            }
        }
    }
}

package struct AldersonScoreRequest: Codable, Sendable, Equatable {
    package var text: String
    package var entityId: String?
    package var surface: String?
    package var timestamp: Double?
    package var httpStatus: Int?
    package var assetCriticality: Float?
    package var routeExpectedProse: Bool?
    package var allowPrefilterBypass: Bool?
    package var format: String?

    enum CodingKeys: String, CodingKey {
        case text
        case entityId = "entity_id"
        case surface
        case timestamp
        case httpStatus = "http_status"
        case assetCriticality = "asset_criticality"
        case routeExpectedProse = "route_expected_prose"
        case allowPrefilterBypass = "allow_prefilter_bypass"
        case format
    }

    package init(
        text: String,
        entityId: String? = nil,
        surface: String? = nil,
        timestamp: Double? = nil,
        format: String? = nil
    ) {
        self.text = text
        self.entityId = entityId
        self.surface = surface
        self.timestamp = timestamp
        self.httpStatus = nil
        self.assetCriticality = nil
        self.routeExpectedProse = nil
        self.allowPrefilterBypass = nil
        self.format = format
    }

    package func validated() throws(BasaltError) -> (event: AldersonValidatedEvent, format: AldersonOutputFormat) {
        let outputFormat = try AldersonGuardrailInputCore.parseFormat(format)
        var raw = AldersonRawEventInput(text: text, entityId: entityId, surface: surface, timestamp: timestamp)
        raw.httpStatus = httpStatus
        raw.assetCriticality = assetCriticality
        raw.routeExpectedProse = routeExpectedProse
        raw.allowPrefilterBypass = allowPrefilterBypass
        let event = try AldersonGuardrailInputCore.validateEvent(raw)
        return (event, outputFormat)
    }
}

package struct AldersonBatchEventInput: Codable, Sendable, Equatable {
    package var text: String
    package var entityId: String?
    package var surface: String?
    package var timestamp: Double?
    package var httpStatus: Int?
    package var assetCriticality: Float?
    package var routeExpectedProse: Bool?
    package var allowPrefilterBypass: Bool?

    enum CodingKeys: String, CodingKey {
        case text
        case entityId = "entity_id"
        case surface
        case timestamp
        case httpStatus = "http_status"
        case assetCriticality = "asset_criticality"
        case routeExpectedProse = "route_expected_prose"
        case allowPrefilterBypass = "allow_prefilter_bypass"
    }

    package func validated(defaultAllowPrefilterBypass: Bool) throws(BasaltError) -> AldersonValidatedEvent {
        var raw = AldersonRawEventInput(text: text, entityId: entityId, surface: surface, timestamp: timestamp)
        raw.httpStatus = httpStatus
        raw.assetCriticality = assetCriticality
        raw.routeExpectedProse = routeExpectedProse
        raw.allowPrefilterBypass = allowPrefilterBypass
        return try AldersonGuardrailInputCore.validateEvent(
            raw,
            defaultAllowPrefilterBypass: defaultAllowPrefilterBypass
        )
    }
}

package struct AldersonBatchRequest: Codable, Sendable, Equatable {
    package var events: [AldersonBatchEventInput]
    package var format: String?
    package var allowPrefilterBypass: Bool?

    enum CodingKeys: String, CodingKey {
        case events
        case format
        case allowPrefilterBypass = "allow_prefilter_bypass"
    }

    package func validated() throws(BasaltError) -> (
        events: [AldersonValidatedEvent],
        plan: AldersonBatchPlan,
        format: AldersonOutputFormat
    ) {
        let outputFormat = try AldersonGuardrailInputCore.parseFormat(format)
        guard !events.isEmpty else {
            throw .invalidRequestStructure(details: "alderson batch requires at least 1 event")
        }
        guard events.count <= AldersonBatchPlanCore.maxBatchSize else {
            throw .invalidRequestStructure(
                details: "alderson batch size \(events.count) exceeds maximum \(AldersonBatchPlanCore.maxBatchSize)"
            )
        }
        let defaultBypass = allowPrefilterBypass ?? false
        var validatedEvents: [AldersonValidatedEvent] = []
        var planItems: [AldersonBatchItem] = []
        validatedEvents.reserveCapacity(events.count)
        planItems.reserveCapacity(events.count)
        for (index, item) in events.enumerated() {
            let validated = try item.validated(defaultAllowPrefilterBypass: defaultBypass)
            validatedEvents.append(validated)
            planItems.append(AldersonBatchItem(
                originalIndex: index,
                entityId: validated.meta.entityId,
                timestamp: validated.meta.timestamp
            ))
        }
        let plan = try AldersonBatchPlanCore.plan(planItems)
        return (validatedEvents, plan, outputFormat)
    }
}

package struct AldersonEnvoyAuthzRequest: Codable, Sendable, Equatable {
    package var text: String
    package var entityId: String?
    package var surface: String?
    package var timestamp: Double?
    package var httpStatus: Int?
    package var assetCriticality: Float?
    package var routeExpectedProse: Bool?
    package var allowPrefilterBypass: Bool?
    package var blockOnIncidentPage: Bool?

    enum CodingKeys: String, CodingKey {
        case text
        case entityId = "entity_id"
        case surface
        case timestamp
        case httpStatus = "http_status"
        case assetCriticality = "asset_criticality"
        case routeExpectedProse = "route_expected_prose"
        case allowPrefilterBypass = "allow_prefilter_bypass"
        case blockOnIncidentPage = "block_on_incident_page"
    }

    package func validated() throws(BasaltError) -> (event: AldersonValidatedEvent, blockOnIncidentPage: Bool) {
        var raw = AldersonRawEventInput(text: text, entityId: entityId, surface: surface, timestamp: timestamp)
        raw.httpStatus = httpStatus
        raw.assetCriticality = assetCriticality
        raw.routeExpectedProse = routeExpectedProse
        raw.allowPrefilterBypass = allowPrefilterBypass
        let event = try AldersonGuardrailInputCore.validateEvent(raw)
        return (event, blockOnIncidentPage ?? false)
    }
}

package struct AldersonBatchJSONResponse: Codable, Sendable, Equatable {
    package let format: String
    package let count: Int
    package let executionOrder: [Int]
    package let results: [AldersonScoreResult]

    enum CodingKeys: String, CodingKey {
        case format
        case count
        case executionOrder = "execution_order"
        case results
    }
}

package struct AldersonBatchOCSFResponse: Codable, Sendable, Equatable {
    package let format: String
    package let count: Int
    package let executionOrder: [Int]
    package let findings: [AldersonOCSFDetectionFinding]

    enum CodingKeys: String, CodingKey {
        case format
        case count
        case executionOrder = "execution_order"
        case findings
    }
}

package struct AldersonEnvoyAuthzResponse: Codable, Sendable, Equatable {
    package let decision: AldersonEnvoyDecision
    package let result: AldersonScoreResult
}

package struct GuardrailsController: Sendable {
    package static let singleBodyLimit = 256 << 10
    package static let batchBodyLimit = 2 << 20
    package static let scorePath = "/v1/guardrails/alderson/score"
    package static let batchPath = "/v1/guardrails/alderson/batch"
    package static let envoyExtAuthzPath = "/v1/guardrails/alderson/envoy/ext_authz"

    package let control: AldersonGuardrailControl?

    package init(control: AldersonGuardrailControl?) {
        self.control = control
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/guardrails/alderson/score") { request, _ in
            await handleScore(request)
        }
        group.post("/guardrails/alderson/batch") { request, _ in
            await handleBatch(request)
        }
        group.post("/guardrails/alderson/envoy/ext_authz") { request, _ in
            await handleEnvoyAuthz(request)
        }
    }
}

private extension GuardrailsController {
    func handleScore(_ request: Request) async -> Response {
        let data: Data
        switch await Self.collectBody(from: request, limit: Self.singleBodyLimit, path: Self.scorePath) {
        case .success(let collected):
            data = collected
        case .failure(let response):
            return response
        }
        guard let parsed = OrderedJSON.decodeExact(
            AldersonScoreRequest.self,
            from: data,
            allowingNull: Self.allowsScoreNull
        ) else {
            return ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(
                    details: "\(Self.scorePath) takes {\"text\", \"entity_id\"?, \"surface\"?, \"timestamp\"?, \"http_status\"?, \"asset_criticality\"?, \"route_expected_prose\"?, \"allow_prefilter_bypass\"?, \"format\"?}"
                ),
                path: Self.scorePath
            )
        }
        let validated: (event: AldersonValidatedEvent, format: AldersonOutputFormat)
        do {
            validated = try parsed.validated()
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.scorePath)
        }
        guard let control else {
            return Self.unavailableResponse(path: Self.scorePath)
        }
        do {
            let result = try await control.score(validated.event)
            switch validated.format {
            case .json:
                return Self.jsonResponse(result)
            case .ocsf:
                let finding = AldersonOCSFDetectionFinding.from(
                    result: result,
                    timestampSeconds: validated.event.meta.timestamp
                )
                return Self.jsonResponse(finding)
            }
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.scorePath)
        }
    }

    func handleBatch(_ request: Request) async -> Response {
        let data: Data
        switch await Self.collectBody(from: request, limit: Self.batchBodyLimit, path: Self.batchPath) {
        case .success(let collected):
            data = collected
        case .failure(let response):
            return response
        }
        guard let parsed = OrderedJSON.decodeExact(
            AldersonBatchRequest.self,
            from: data,
            allowingNull: Self.allowsBatchNull
        ) else {
            return ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(
                    details: "\(Self.batchPath) takes {\"events\": [...], \"format\"?, \"allow_prefilter_bypass\"?}"
                ),
                path: Self.batchPath
            )
        }
        let validated: (events: [AldersonValidatedEvent], plan: AldersonBatchPlan, format: AldersonOutputFormat)
        do {
            validated = try parsed.validated()
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.batchPath)
        }
        guard let control else {
            return Self.unavailableResponse(path: Self.batchPath)
        }
        let orderedInputs = validated.plan.executionOrder.map { validated.events[$0] }
        do {
            let orderedResults = try await control.scoreBatch(orderedInputs)
            let restored = try validated.plan.restoreOriginalOrder(orderedResults)
            return Self.batchResponse(
                restored: restored,
                events: validated.events,
                executionOrder: validated.plan.executionOrder,
                format: validated.format
            )
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.batchPath)
        }
    }

    func handleEnvoyAuthz(_ request: Request) async -> Response {
        let data: Data
        switch await Self.collectBody(from: request, limit: Self.singleBodyLimit, path: Self.envoyExtAuthzPath) {
        case .success(let collected):
            data = collected
        case .failure(let response):
            return response
        }
        guard let parsed = OrderedJSON.decodeExact(
            AldersonEnvoyAuthzRequest.self,
            from: data,
            allowingNull: Self.allowsEnvoyNull
        ) else {
            return ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(
                    details: "\(Self.envoyExtAuthzPath) takes {\"text\", \"entity_id\"?, \"surface\"?, \"timestamp\"?, \"http_status\"?, \"asset_criticality\"?, \"route_expected_prose\"?, \"allow_prefilter_bypass\"?, \"block_on_incident_page\"?}"
                ),
                path: Self.envoyExtAuthzPath
            )
        }
        let validated: (event: AldersonValidatedEvent, blockOnIncidentPage: Bool)
        do {
            validated = try parsed.validated()
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.envoyExtAuthzPath)
        }
        guard let control else {
            return Self.unavailableResponse(path: Self.envoyExtAuthzPath)
        }
        do {
            let result = try await control.score(validated.event)
            let decision = AldersonEnvoyDecision.evaluate(
                result,
                blockOnIncidentPage: validated.blockOnIncidentPage
            )
            let status: HTTPResponse.Status = decision.allowed ? .ok : .forbidden
            let payload = AldersonEnvoyAuthzResponse(decision: decision, result: result)
            return Self.jsonResponse(payload, status: status, extraHeaders: decision.headers)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.envoyExtAuthzPath)
        }
    }
}

private extension GuardrailsController {
    static let optionalEventKeys: Set<String> = [
        "entity_id",
        "surface",
        "timestamp",
        "http_status",
        "asset_criticality",
        "route_expected_prose",
        "allow_prefilter_bypass",
    ]
    static let optionalScoreKeys: Set<String> = optionalEventKeys.union(["format"])
    static let optionalEnvoyKeys: Set<String> = optionalEventKeys.union(["block_on_incident_page"])
    static let optionalBatchTopKeys: Set<String> = ["format", "allow_prefilter_bypass"]

    enum BodyReadOutcome: Sendable {
        case success(Data)
        case failure(Response)
    }

    static func collectBody(from request: Request, limit: Int, path: String) async -> BodyReadOutcome {
        do {
            let buffer = try await request.body.collect(upTo: limit)
            return .success(Data(buffer.readableBytesView))
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return .failure(
                ProviderErrorResponse.response(
                    status: .contentTooLarge,
                    message: "Request body exceeds \(limit >> 10) KB limit.",
                    path: path
                )
            )
        } catch {
            return .failure(
                ProviderErrorResponse.response(
                    status: .badRequest,
                    message: "Unable to read request body for \(path).",
                    path: path
                )
            )
        }
    }

    static func unavailableResponse(path: String) -> Response {
        ProviderErrorResponse.response(
            status: .serviceUnavailable,
            message: "Alderson guardrail runner is not configured on this server.",
            path: path
        )
    }

    static func batchResponse(
        restored: [AldersonScoreResult],
        events: [AldersonValidatedEvent],
        executionOrder: [Int],
        format: AldersonOutputFormat
    ) -> Response {
        switch format {
        case .json:
            return jsonResponse(AldersonBatchJSONResponse(
                format: AldersonOutputFormat.json.rawValue,
                count: restored.count,
                executionOrder: executionOrder,
                results: restored
            ))
        case .ocsf:
            let findings = restored.enumerated().map { idx, result in
                AldersonOCSFDetectionFinding.from(
                    result: result,
                    timestampSeconds: events[idx].meta.timestamp
                )
            }
            return jsonResponse(AldersonBatchOCSFResponse(
                format: AldersonOutputFormat.ocsf.rawValue,
                count: findings.count,
                executionOrder: executionOrder,
                findings: findings
            ))
        }
    }

    static func allowsScoreNull(key: String, parent: String) -> Bool {
        parent.isEmpty && optionalScoreKeys.contains(key)
    }

    static func allowsBatchNull(key: String, parent: String) -> Bool {
        if parent == "events" { return optionalEventKeys.contains(key) }
        return parent.isEmpty && optionalBatchTopKeys.contains(key)
    }

    static func allowsEnvoyNull(key: String, parent: String) -> Bool {
        parent.isEmpty && optionalEnvoyKeys.contains(key)
    }

    static func jsonResponse(
        _ value: some Encodable,
        status: HTTPResponse.Status = .ok,
        extraHeaders: [String: String] = [:]
    ) -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        do {
            var buffer = ByteBuffer()
            try buffer.writeBytes(encoder.encode(value))
            var headers: HTTPFields = [.contentType: "application/json"]
            for key in extraHeaders.keys.sorted() {
                if let name = HTTPField.Name(key), let val = extraHeaders[key] {
                    headers[name] = val
                }
            }
            return Response(
                status: status,
                headers: headers,
                body: ResponseBody(byteBuffer: buffer)
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError,
                message: "Failed to encode Alderson guardrail response.",
                shape: .openAI
            )
        }
    }
}
