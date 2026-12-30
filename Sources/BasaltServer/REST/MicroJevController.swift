import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct MicroJevGuardrailRequest: Codable, Sendable, Equatable {
    package static let maxCustomLabels = 64

    package var input: String
    package var profile: String?
    package var labels: [String]?
    package var calibration: MicroJevCalibration?
    package var threshold: Double?
    package var latencyBudgetMs: Double?

    enum CodingKeys: String, CodingKey {
        case input
        case profile
        case labels
        case calibration
        case threshold
        case latencyBudgetMs = "latency_budget_ms"
    }

    package init(
        input: String,
        profile: String? = nil,
        labels: [String]? = nil,
        calibration: MicroJevCalibration? = nil,
        threshold: Double? = nil,
        latencyBudgetMs: Double? = nil
    ) {
        self.input = input
        self.profile = profile
        self.labels = labels
        self.calibration = calibration
        self.threshold = threshold
        self.latencyBudgetMs = latencyBudgetMs
    }

    package func validated(
        defaultProfile: MicroJevProfile,
        requireRoutingProfile: Bool
    ) throws(BasaltError) -> MicroJevValidatedRequest {
        guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "micro-jev request requires non-empty input")
        }
        let resolvedProfile = try Self.resolveProfile(name: profile, labels: labels, defaultProfile: defaultProfile)
        if requireRoutingProfile, resolvedProfile.isFailClosedGuard {
            throw .invalidRequestStructure(
                details: "profile '\(resolvedProfile.name)' is a fail-closed guard; use \(MicroJevController.classifyPath)"
            )
        }
        let resolvedCalibration = calibration ?? .identity
        try resolvedCalibration.validate(forLabelCount: resolvedProfile.labels.count)
        let resolvedThreshold = threshold ?? resolvedProfile.defaultThreshold
        guard resolvedThreshold.isFinite, resolvedThreshold > 0.0, resolvedThreshold <= 1.0 else {
            throw .invalidRequestStructure(details: "micro-jev threshold must be finite in (0, 1]")
        }
        let resolvedBudget = latencyBudgetMs ?? resolvedProfile.latencyBudgetMs
        guard resolvedBudget.isFinite, resolvedBudget > 0.0 else {
            throw .invalidRequestStructure(details: "micro-jev latency_budget_ms must be finite and > 0")
        }
        return MicroJevValidatedRequest(
            input: input,
            profile: resolvedProfile,
            calibration: resolvedCalibration,
            threshold: resolvedThreshold,
            latencyBudgetMs: resolvedBudget
        )
    }

    private static func resolveProfile(
        name: String?,
        labels: [String]?,
        defaultProfile: MicroJevProfile
    ) throws(BasaltError) -> MicroJevProfile {
        guard let name else {
            guard labels == nil else {
                throw .invalidRequestStructure(details: "custom labels require profile=\"custom\"")
            }
            return defaultProfile
        }
        switch name {
        case "shell_guard":
            try rejectLabelsOnPreset(labels, profile: name)
            return .shellGuard
        case "five_way_intent_router":
            try rejectLabelsOnPreset(labels, profile: name)
            return .fiveWayIntentRouter
        case "legal_clause_risk":
            try rejectLabelsOnPreset(labels, profile: name)
            return .legalClauseRisk
        case "custom":
            guard let labels else {
                throw .invalidRequestStructure(details: "profile=\"custom\" requires labels array with 2...\(maxCustomLabels) unique non-empty strings")
            }
            guard labels.count <= maxCustomLabels else {
                throw .invalidRequestStructure(details: "custom profile exceeds maximum \(maxCustomLabels) labels")
            }
            let custom = MicroJevProfile.custom(labels: labels)
            guard custom.hasValidLabels else {
                throw .invalidRequestStructure(details: "custom labels must contain at least 2 unique non-empty strings")
            }
            return custom
        default:
            throw .invalidRequestStructure(
                details: "unknown micro-jev profile '\(name)'; expected shell_guard, five_way_intent_router, legal_clause_risk, or custom"
            )
        }
    }

    private static func rejectLabelsOnPreset(_ labels: [String]?, profile: String) throws(BasaltError) {
        guard labels == nil else {
            throw .invalidRequestStructure(details: "preset profile '\(profile)' does not accept custom labels")
        }
    }
}

package struct MicroJevValidatedRequest: Sendable, Equatable {
    package let input: String
    package let profile: MicroJevProfile
    package let calibration: MicroJevCalibration
    package let threshold: Double
    package let latencyBudgetMs: Double

    package init(
        input: String,
        profile: MicroJevProfile,
        calibration: MicroJevCalibration = .identity,
        threshold: Double? = nil,
        latencyBudgetMs: Double = MicroJevClassifierCore.defaultLatencyBudgetMs
    ) {
        self.input = input
        self.profile = profile
        self.calibration = calibration
        self.threshold = threshold ?? profile.defaultThreshold
        self.latencyBudgetMs = latencyBudgetMs
    }
}

package struct MicroJevGuardrailResponse: Codable, Sendable, Equatable {
    package let action: MicroJevAction
    package let profile: String
    package let labels: [String]
    package let predictedLabel: String?
    package let topCandidateLabel: String?
    package let predictedIndex: Int?
    package let confidence: Double
    package let threshold: Double
    package let margin: Double
    package let probabilities: [Double]
    package let logProbabilities: [Double]
    package let isFailClosed: Bool
    package let failureReason: MicroJevFailureReason?
    package let elapsedMs: Double
    package let latencyBudgetMs: Double
    package let withinLatencyBudget: Bool
    package let runtimeError: String?
    package let telemetry: MicroJevTelemetrySnapshot

    enum CodingKeys: String, CodingKey {
        case action
        case profile
        case labels
        case predictedLabel = "predicted_label"
        case topCandidateLabel = "top_candidate_label"
        case predictedIndex = "predicted_index"
        case confidence
        case threshold
        case margin
        case probabilities
        case logProbabilities = "log_probabilities"
        case isFailClosed = "is_fail_closed"
        case failureReason = "failure_reason"
        case elapsedMs = "elapsed_ms"
        case latencyBudgetMs = "latency_budget_ms"
        case withinLatencyBudget = "within_latency_budget"
        case runtimeError = "runtime_error"
        case telemetry
    }

    package init(
        decision: MicroJevDecision,
        latencyBudgetMs: Double = MicroJevClassifierCore.defaultLatencyBudgetMs,
        withinLatencyBudget: Bool? = nil,
        runtimeError: String? = nil
    ) {
        self.action = decision.action
        self.profile = decision.profile.name
        self.labels = decision.profile.labels
        self.predictedLabel = decision.predictedLabel
        self.topCandidateLabel = decision.topCandidateLabel
        self.predictedIndex = decision.predictedIndex
        self.confidence = decision.confidence
        self.threshold = decision.threshold
        self.margin = decision.margin
        self.probabilities = decision.probabilities
        self.logProbabilities = decision.logProbabilities
        self.isFailClosed = decision.isFailClosed
        self.failureReason = decision.failureReason
        self.elapsedMs = decision.telemetry.microJevMs
        self.latencyBudgetMs = latencyBudgetMs
        self.withinLatencyBudget = withinLatencyBudget ?? !decision.telemetry.exceededLatencyBudget
        self.runtimeError = runtimeError
        self.telemetry = decision.telemetry
    }
}

package struct MicroJevGuardrailControl: Sendable {
    package typealias Handler = @Sendable (MicroJevValidatedRequest) async throws(BasaltError) -> MicroJevGuardrailResponse

    package let classify: Handler
    package let route: Handler

    package init(classify: @escaping Handler, route: @escaping Handler) {
        self.classify = classify
        self.route = route
    }

    package init(handler: @escaping Handler) {
        self.classify = handler
        self.route = handler
    }
}

package struct MicroJevController: Sendable {
    package static let bodyLimit = 256 << 10
    package static let classifyPath = "/v1/guardrails/micro-jev/classify"
    package static let routePath = "/v1/guardrails/micro-jev/route"

    private static let optionalTopLevelKeys: Set<String> = [
        "profile",
        "labels",
        "calibration",
        "threshold",
        "latency_budget_ms",
    ]

    package let control: MicroJevGuardrailControl?

    package init(control: MicroJevGuardrailControl?) {
        self.control = control
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/guardrails/micro-jev/classify") { request, _ in
            await handle(
                request,
                path: Self.classifyPath,
                defaultProfile: .shellGuard,
                requireRoutingProfile: false,
                run: control?.classify
            )
        }
        group.post("/guardrails/micro-jev/route") { request, _ in
            await handle(
                request,
                path: Self.routePath,
                defaultProfile: .fiveWayIntentRouter,
                requireRoutingProfile: true,
                run: control?.route
            )
        }
    }
}

private extension MicroJevController {
    func handle(
        _ request: Request,
        path: String,
        defaultProfile: MicroJevProfile,
        requireRoutingProfile: Bool,
        run: MicroJevGuardrailControl.Handler?
    ) async -> Response {
        let data: Data
        switch await Self.collectBody(from: request, path: path) {
        case .success(let collected):
            data = collected
        case .failure(let errorResponse):
            return errorResponse
        }
        guard let parsed = OrderedJSON.decodeExact(
            MicroJevGuardrailRequest.self,
            from: data,
            allowingNull: Self.allowsNull
        ) else {
            return ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(
                    details: "\(path) takes {\"input\": \"<text>\", \"profile\"?, \"labels\"?, \"calibration\"?, \"threshold\"?, \"latency_budget_ms\"?}"
                ),
                path: path
            )
        }
        let validated: MicroJevValidatedRequest
        do {
            validated = try parsed.validated(
                defaultProfile: defaultProfile,
                requireRoutingProfile: requireRoutingProfile
            )
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
        guard let run else {
            return ProviderErrorResponse.response(
                status: .serviceUnavailable,
                message: "Micro-Jev guardrail runner is not configured on this server.",
                path: path
            )
        }
        do {
            return Self.jsonResponse(try await run(validated))
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }

    enum BodyReadOutcome: Sendable {
        case success(Data)
        case failure(Response)
    }

    static func collectBody(from request: Request, path: String) async -> BodyReadOutcome {
        do {
            let buffer = try await request.body.collect(upTo: Self.bodyLimit)
            return .success(Data(buffer.readableBytesView))
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return .failure(
                ProviderErrorResponse.response(
                    status: .contentTooLarge,
                    message: "Request body exceeds \(Self.bodyLimit >> 10) KB limit.",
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

    static func allowsNull(key: String, parent: String) -> Bool {
        if parent == "calibration" { return key == "platt" }
        guard parent.isEmpty else { return false }
        return optionalTopLevelKeys.contains(key)
    }

    static func jsonResponse(_ value: some Encodable) -> Response {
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
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: ResponseBody(byteBuffer: buffer)
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError,
                message: "Failed to encode Micro-Jev response.",
                shape: .openAI
            )
        }
    }
}
