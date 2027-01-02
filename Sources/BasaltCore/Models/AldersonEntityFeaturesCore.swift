import Foundation

public struct AldersonEventMetadata: Sendable, Codable, Equatable {
    public var entityId: String
    public var surface: String
    public var timestamp: Double
    public var httpStatus: Int?
    public var assetCriticality: Float
    public var routeExpectedProse: Bool

    public init(
        entityId: String = "anon",
        surface: String = "auto",
        timestamp: Double = 0.0,
        httpStatus: Int? = nil,
        assetCriticality: Float = 0.5,
        routeExpectedProse: Bool = false
    ) {
        self.entityId = entityId
        self.surface = surface
        self.timestamp = timestamp
        self.httpStatus = httpStatus
        self.assetCriticality = assetCriticality
        self.routeExpectedProse = routeExpectedProse
    }
}

public enum AldersonEntityFeaturesCore: Sendable {
    public static let ctxDim = 28

    public static func detectSurface(_ text: String, hint: String = "auto") -> String {
        switch hint {
        case "http_waf", "cloud_iam", "host_ebpf", "mcp_agent":
            return hint
        default:
            break
        }
        if text.hasPrefix("op=mcp:") || text.contains(" op=mcp:") { return "mcp_agent" }
        if text.hasPrefix("method=") || text.contains(" method=") || text.hasPrefix("GET ") || text.hasPrefix("POST ") || text.hasPrefix("PUT ") || text.hasPrefix("DELETE ") {
            return "http_waf"
        }
        let hostTokens = ["op=ebpf_", "op=process_", "op=file_", "op=registry_", "op=dns_query", "bin=", "cmd="]
        if hostTokens.contains(where: text.contains) { return "host_ebpf" }
        return "cloud_iam"
    }

    public static func extractContextVector(
        text: String,
        meta: AldersonEventMetadata,
        dtSeconds: Float,
        priorError: Bool = false,
        entitySeenCount: Int = 0
    ) -> (features: [Float], surface: String, isError: Bool) {
        var vec = [Float](repeating: 0.0, count: ctxDim)
        let surface = detectSurface(text, hint: meta.surface)
        let lowered = text.lowercased()
        let isError = applyStatusAndSecurityFlags(
            text: text, lowered: lowered, status: meta.httpStatus, priorError: priorError, into: &vec)
        vec[surfaceFeatureIndex(surface)] = 1.0
        vec[19] = Float(1.0 / (1.0 + 0.5 * Double(max(0, entitySeenCount))))
        vec[21] = meta.routeExpectedProse ? 1.0 : 0.0
        vec[22] = min(1.0, max(0.0, meta.assetCriticality))
        applyTimingAndEgressFlags(dtSeconds: dtSeconds, lowered: lowered, into: &vec)
        return (vec, surface, isError)
    }

    private static func applyStatusAndSecurityFlags(
        text: String,
        lowered: String,
        status: Int?,
        priorError: Bool,
        into vec: inout [Float]
    ) -> Bool {
        let isDenied = hasAccessDenied(lowered, status: status)
        let is4xx = status.map { (400 ..< 500).contains($0) } == true || isDenied
        let is5xx = status.map { $0 >= 500 } == true
        let is2xx = status.map { (200 ..< 300).contains($0) } == true || (text.contains("status=Success") && !isDenied)
        vec[8] = is2xx ? 1.0 : 0.0
        vec[9] = is4xx ? 1.0 : 0.0
        vec[10] = is5xx ? 1.0 : 0.0
        vec[11] = isDenied ? 1.0 : 0.0
        vec[12] = hasPrivilegeOrSecretIndicator(lowered) ? 1.0 : 0.0
        vec[13] = (priorError && is2xx) ? 1.0 : 0.0
        return is4xx || is5xx || isDenied
    }

    private static func applyTimingAndEgressFlags(
        dtSeconds: Float,
        lowered: String,
        into vec: inout [Float]
    ) {
        let dt = max(0.0, Double(dtSeconds))
        vec[23] = Float(min(1.0, log1p(dt) / 8.0))
        vec[24] = (dt > 0.0 && dt < 2.0) ? 1.0 : 0.0
        vec[25] = (dt >= 10.0 && dt <= 60.0) ? 1.0 : 0.0
        vec[26] = dt > 300.0 ? 1.0 : 0.0
        vec[27] = hasExternalEgressIndicator(lowered) ? 1.0 : 0.0
    }

    public static func classifyTier(
        baseLogit: Float,
        eventLogit: Float,
        entityLogit: Float,
        prefilterScore: Float?,
        config: AldersonConfiguration
    ) -> AldersonTier {
        guard hasValidTierInputs(
            baseLogit: baseLogit,
            eventLogit: eventLogit,
            entityLogit: entityLogit,
            prefilterScore: prefilterScore,
            config: config
        ) else {
            return .autoBlock
        }
        let soloHit = baseLogit >= config.inlineNeuralSoloThreshold
        let concordantHit = baseLogit >= config.inlineNeuralBlockThreshold
            && (prefilterScore.map { $0 >= config.prefilterConcordanceThreshold } ?? false)
        if soloHit || concordantHit {
            return .autoBlock
        }
        if entityLogit >= config.defaultThreshold + 0.85 || eventLogit >= config.inlineNeuralBlockThreshold {
            return .incidentPage
        }
        if eventLogit >= config.inlineThreshold || entityLogit >= config.defaultThreshold {
            return .verify
        }
        return .allow
    }

    private static func hasValidTierInputs(
        baseLogit: Float,
        eventLogit: Float,
        entityLogit: Float,
        prefilterScore: Float?,
        config: AldersonConfiguration
    ) -> Bool {
        let logitsOK = !baseLogit.isNaN && !eventLogit.isNaN && !entityLogit.isNaN
            && !(prefilterScore?.isNaN ?? false)
        let thresholdsOK = config.inlineNeuralSoloThreshold.isFinite
            && config.inlineNeuralBlockThreshold.isFinite
            && config.prefilterConcordanceThreshold.isFinite
            && config.defaultThreshold.isFinite
            && config.inlineThreshold.isFinite
        return logitsOK && thresholdsOK
    }

    public static func stageBreakdown(
        stageLogits: [Float],
        threshold: Float
    ) -> (probabilities: [String: Float], active: [String]) {
        let stages = AldersonStage.allCases
        var probs: [String: Float] = [:]
        var active: [String] = []
        let count = min(stages.count, stageLogits.count)
        for idx in 0 ..< count {
            let p = Float(1.0 / (1.0 + exp(Double(-stageLogits[idx]))))
            let name = stages[idx].rawValue
            probs[name] = p
            if p >= threshold { active.append(name) }
        }
        return (probs, active)
    }
}

private extension AldersonEntityFeaturesCore {
    static func surfaceFeatureIndex(_ surface: String) -> Int {
        switch surface {
        case "http_waf": 14
        case "cloud_iam": 15
        case "host_ebpf": 16
        case "mcp_agent": 17
        default: 15
        }
    }

    static func hasAccessDenied(_ lowered: String, status: Int?) -> Bool {
        if status == 401 || status == 403 { return true }
        let markers = ["err=accessdenied", "err=unauthorized", "err=forbidden", "status=failure", "code=403", "code=401"]
        return markers.contains(where: lowered.contains)
    }

    static func hasPrivilegeOrSecretIndicator(_ lowered: String) -> Bool {
        let markers = [
            "secretsmanager:", "kms:decrypt", "sts:assumerole", "iam:create", "iam:attach",
            "iam:put", "iam:passrole", "cloudtrail:deletetrail", "cloudtrail:stoplogging",
            "guardduty:deletedetector", "keyvault", "exec_shell", "sudo ", "/etc/shadow",
            "mimikatz", "dump_secrets",
        ]
        return markers.contains(where: lowered.contains)
    }

    static func hasExternalEgressIndicator(_ lowered: String) -> Bool {
        let markers = [
            "webhook", "pastebin", "oast.", "interact.sh", "ngrok", "burpcollaborator",
            "transfer.sh", "curl ", "wget ", "http_post", "exfil", "169.254.169.254",
            "metadata.google.internal",
        ]
        return markers.contains(where: lowered.contains)
    }
}
