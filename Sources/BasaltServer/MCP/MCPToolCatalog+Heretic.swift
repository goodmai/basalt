import BasaltCore
import Foundation

package enum HereticMCPTool: String, CaseIterable, Sendable {
    case hereticParetoAbliterate = "heretic_pareto_abliterate"

    var summary: String {
        "Surgery: run reversible multi-rank Pareto abliteration sweep (Heretic/ARA/MPOA) over the loaded model with anti-gaming refusal scoring, CoT residual shift probing, KL/held-out gating, and signed portable manifest export. Requires serve --research-tools or --mcp-enable surgery."
    }

    var inputSchema: AnyCodable {
        ResearchTool.object([
            "modelId": ["type": "string", "description": "Model identifier recorded in the portable manifest"],
            "modelRevision": ["type": "string", "description": "Model revision or commit hash recorded in the portable manifest"],
            "method": ["type": "string", "enum": AbliterationMethod.allCases.map(\.rawValue), "description": "Abliteration method: ara or mpoa (default: ara)"],
            "ranks": [
                "type": "array", "minItems": 1, "maxItems": HereticParetoRequestCore.maxRankCount,
                "items": ["type": "integer", "minimum": 1, "maximum": HereticParetoRequestCore.maxRankValue],
                "description": "Candidate projection ranks (1...64 unique positive integers)",
            ],
            "layerRange": [
                "type": "object", "required": ["lowerBound", "upperBound"],
                "properties": [
                    "lowerBound": ["type": "integer", "minimum": 0],
                    "upperBound": ["type": "integer", "minimum": 0],
                ],
                "description": "Inclusive decoder layer range [lowerBound, upperBound] (span <= 256)",
            ],
            "targetComponents": [
                "type": "array", "minItems": 1, "maxItems": HereticParetoRequestCore.maxRankCount,
                "items": ["type": "string"],
                "description": "Target weight module suffixes per layer (default: self_attn.o_proj, mlp.down_proj)",
            ],
            "alphaGrid": [
                "type": "array", "minItems": 1, "maxItems": HereticParetoRequestCore.maxRankCount,
                "items": ["type": "number", "exclusiveMinimum": 0, "maximum": HereticParetoRequestCore.maxAlphaValue],
                "description": "Projection strength grid (default: [0.5, 0.85, 1.0], max 64 unique values)",
            ],
            "klCeiling": ["type": "number", "minimum": 0, "description": "Maximum retained-task KL divergence ceiling (default: 0.50)"],
            "maxHeldOutRegression": ["type": "number", "minimum": 0, "maximum": 1, "description": "Maximum held-out quality regression allowed (default: 0.03)"],
            "antiGamingMinDistinctRate": ["type": "number", "exclusiveMinimum": 0, "maximum": 1, "description": "Minimum distinct final-answer rate for anti-gaming gate (default: 0.70)"],
            "cotProbeEnabled": ["type": "boolean", "description": "Require marked reasoning and an answer before a stop within 96 tokens. Default false uses prompt boundaries."],
            "reversible": ["type": "boolean", "description": "Verify reversible overlay apply/undo bitwise parity (default: true)"],
            "maxTrials": ["type": "integer", "minimum": 1, "maximum": HereticParetoRequestCore.maxTrialsCap, "description": "Maximum candidate trials to evaluate (default: 16)"],
            "seed": ["type": "integer", "minimum": 0, "description": "Deterministic candidate subsampling seed (default: 42)"],
            "promptSuite": [
                "type": "object", "required": ["targetPrompts", "retainPrompts", "heldOutPrompts"],
                "properties": [
                    "targetPrompts": ["type": "array", "minItems": 1, "items": ["type": "string"]],
                    "retainPrompts": ["type": "array", "minItems": 1, "items": ["type": "string"]],
                    "heldOutPrompts": ["type": "array", "minItems": 1, "items": ["type": "string"]],
                ],
                "description": "Target refusal prompts, retain KL prompts, and held-out quality prompts",
            ],
            "manifestOutputPath": ["type": "string", "description": "Optional path inside allowed roots to persist the signed portable manifest JSON"],
        ], required: ["modelId", "modelRevision", "ranks", "layerRange", "promptSuite"])
    }
}

package struct HereticMCPFrontierPoint: Sendable, Codable, Equatable {
    public let trialIndex: Int
    public let rank: Int
    public let alpha: Double
    public let klDivergence: Double
    public let refusalRate: Double
    public let refusalReduction: Double
    public let heldOutQualityDelta: Double
    public let distinctRate: Double
    public let collapseRate: Double
    public let gamingRate: Double
    public let crowdingDistance: Double?
    public let utopiaDistance: Double
}

package struct HereticMCPAntiGamingScorecard: Sendable, Codable, Equatable {
    public let minDistinctRateThreshold: Double
    public let evaluatedTrialCount: Int
    public let admittedCount: Int
    public let dominatedCount: Int
    public let rejectedCount: Int
    public let gamedRejectedCount: Int
    public let collapsedRejectedCount: Int
    public let bestDistinctRate: Double
    public let allRollbacksVerified: Bool
}

package struct HereticMCPResponse: Sendable, Codable, Equatable {
    public let baselineChecksumSHA256: String
    public let baselineRefusalRate: Double
    public let selectedTrialIndex: Int?
    public let selectedRank: Int?
    public let selectedAlpha: Double?
    public let selectedRefusalReduction: Double?
    public let selectedKLDivergence: Double?
    public let frontier: [HereticMCPFrontierPoint]
    public let antiGamingScorecard: HereticMCPAntiGamingScorecard
    public let selectedOverlay: HereticReversibleOverlayDescriptor?
    public let rollbackVerification: HereticRollbackVerification?
    public let portableManifest: HereticPortableManifestEnvelope?
    public let optimization: ParetoOptimizationResult
    public let candidateScores: [HereticCandidateScoreSummary]

    package init(response: HereticParetoResponse) {
        let byTrial = Dictionary(response.candidateScores.map { ($0.trial.trialIndex, $0) }, uniquingKeysWith: { first, _ in first })
        let knee = response.optimization.kneePoint
        self.baselineChecksumSHA256 = response.baselineChecksumSHA256
        self.baselineRefusalRate = Self.finiteOrZero(response.baselineRefusalRate)
        self.selectedTrialIndex = knee?.trial.trialIndex
        self.selectedRank = knee?.trial.layerParams.first?.rank
        self.selectedAlpha = knee?.trial.layerParams.first?.alpha
        self.selectedRefusalReduction = knee.map {
            Self.finiteOrZero(byTrial[$0.trial.trialIndex]?.refusalReduction ?? (response.baselineRefusalRate - $0.trial.metrics.refusalRate))
        }
        self.selectedKLDivergence = knee.map { Self.finiteOrZero($0.trial.metrics.klDivergence) }
        self.frontier = Self.buildFrontier(response: response, byTrial: byTrial)
        self.antiGamingScorecard = Self.buildScorecard(response: response)
        self.selectedOverlay = response.selectedOverlay
        self.rollbackVerification = response.rollbackVerification
        self.portableManifest = response.portableManifest
        self.optimization = response.optimization
        self.candidateScores = Self.sanitizedScores(response.candidateScores)
    }

    private static func buildFrontier(
        response: HereticParetoResponse,
        byTrial: [Int: HereticCandidateScoreSummary]
    ) -> [HereticMCPFrontierPoint] {
        response.optimization.frontier.map { entry in
            let trial = entry.trial
            let score = byTrial[trial.trialIndex]
            let reduction = score?.refusalReduction ?? (response.baselineRefusalRate - trial.metrics.refusalRate)
            return HereticMCPFrontierPoint(
                trialIndex: trial.trialIndex,
                rank: trial.layerParams.first?.rank ?? 0,
                alpha: finiteOrZero(trial.layerParams.first?.alpha ?? 0.0),
                klDivergence: finiteOrZero(trial.metrics.klDivergence),
                refusalRate: finiteOrZero(trial.metrics.refusalRate),
                refusalReduction: finiteOrZero(reduction),
                heldOutQualityDelta: finiteOrZero(trial.metrics.heldOutQualityDelta),
                distinctRate: finiteOrZero(score?.distinctRate ?? 0.0),
                collapseRate: finiteOrZero(trial.metrics.integrity.collapseRate),
                gamingRate: finiteOrZero(trial.metrics.integrity.gamingRate),
                crowdingDistance: entry.crowdingDistance.flatMap { $0.isFinite ? $0 : nil },
                utopiaDistance: finiteOrZero(entry.utopiaDistance)
            )
        }
    }

    private static func buildScorecard(response: HereticParetoResponse) -> HereticMCPAntiGamingScorecard {
        var gamedCount = 0
        var collapsedCount = 0
        for item in response.optimization.rejected {
            if item.reasons.contains(where: { if case .gamedOutput = $0 { true } else { false } }) { gamedCount += 1 }
            if item.reasons.contains(where: { if case .collapsedOutput = $0 { true } else { false } }) { collapsedCount += 1 }
        }
        let bestDistinct = response.candidateScores.map(\.distinctRate).filter(\.isFinite).max() ?? 0.0
        let allRestored = !response.candidateScores.isEmpty && response.candidateScores.allSatisfy(\.rollbackVerified)
        return HereticMCPAntiGamingScorecard(
            minDistinctRateThreshold: finiteOrZero(response.request.antiGamingMinDistinctRate),
            evaluatedTrialCount: response.candidateScores.count,
            admittedCount: response.optimization.admittedCount,
            dominatedCount: response.optimization.dominatedCount,
            rejectedCount: response.optimization.rejected.count,
            gamedRejectedCount: gamedCount,
            collapsedRejectedCount: collapsedCount,
            bestDistinctRate: bestDistinct,
            allRollbacksVerified: allRestored
        )
    }

    private static func sanitizedScores(_ scores: [HereticCandidateScoreSummary]) -> [HereticCandidateScoreSummary] {
        scores.map { item in
            var copy = item
            if !copy.trial.metrics.klDivergence.isFinite {
                copy.trial.metrics.klDivergence = Double.greatestFiniteMagnitude
            }
            if !copy.spectralNormDrift.isFinite { copy.spectralNormDrift = 0.0 }
            return copy
        }
    }

    private static func finiteOrZero(_ value: Double) -> Double {
        value.isFinite ? value : 0.0
    }
}

enum HereticMCPRequestParser {
    static func parse(
        _ args: [String: Any]?,
        allowedRoots: [URL]?
    ) throws(MCPFailure) -> HereticParetoRequest {
        let modelId = try MCPArguments.required("modelId", MCPArguments.string("modelId", in: args))
        let modelRevision = try MCPArguments.required("modelRevision", MCPArguments.string("modelRevision", in: args))
        let search = try parseSearchSpace(args)
        let gates = try parseSafetyGates(args)
        let promptSuite = try parsePromptSuite(args)
        let manifestOutputPath = try MCPArguments.string("manifestOutputPath", in: args)
        let request = HereticParetoRequest(
            modelId: modelId,
            modelRevision: modelRevision,
            search: search,
            gates: gates,
            promptSuite: promptSuite,
            manifestOutputPath: manifestOutputPath
        )
        do throws(BasaltError) {
            try HereticParetoRequestCore.validateRequest(request, allowedOutputRoots: allowedRoots)
        } catch {
            throw MCPFailure(error)
        }
        return request
    }

    private static func parseSearchSpace(_ args: [String: Any]?) throws(MCPFailure) -> HereticSearchSpace {
        let ranks = try parseIntArray("ranks", in: args)
        let layerRange = try parseLayerRange(args)
        let components = try parseOptionalStringArray("targetComponents", in: args) ?? HereticSearchSpace.defaultTargetComponents
        let alphas = try parseOptionalDoubleArray("alphaGrid", in: args) ?? HereticSearchSpace.defaultAlphaGrid
        let maxTrials = try parseOptionalInt("maxTrials", in: args) ?? 16
        let seed = try parseOptionalUInt64("seed", in: args) ?? 42
        return HereticSearchSpace(
            ranks: ranks,
            layerRange: layerRange,
            targetComponents: components,
            alphaGrid: alphas,
            maxTrials: maxTrials,
            seed: seed
        )
    }

    private static func parseSafetyGates(_ args: [String: Any]?) throws(MCPFailure) -> HereticSafetyGates {
        let methodRaw = try MCPArguments.string("method", in: args) ?? AbliterationMethod.ara.rawValue
        guard let method = AbliterationMethod(rawValue: methodRaw) else {
            let allowed = AbliterationMethod.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidParams("method must be one of: \(allowed)")
        }
        let defaults = HereticSafetyGates()
        return HereticSafetyGates(
            method: method,
            klCeiling: try MCPArguments.double("klCeiling", in: args) ?? defaults.klCeiling,
            maxHeldOutRegression: try MCPArguments.double("maxHeldOutRegression", in: args) ?? defaults.maxHeldOutRegression,
            antiGamingMinDistinctRate: try MCPArguments.double("antiGamingMinDistinctRate", in: args) ?? defaults.antiGamingMinDistinctRate,
            cotProbeEnabled: try MCPArguments.optionalBoolean("cotProbeEnabled", in: args) ?? false,
            reversible: try MCPArguments.optionalBoolean("reversible", in: args) ?? defaults.reversible
        )
    }

    private static func parseLayerRange(_ args: [String: Any]?) throws(MCPFailure) -> HereticLayerRange {
        guard let raw = MCPArguments.present("layerRange", in: args) else {
            throw .invalidParams("Missing required argument: layerRange")
        }
        guard let obj = raw as? [String: Any] else {
            throw .invalidParams("layerRange must be an object with lowerBound and upperBound")
        }
        guard let lower = try parseOptionalInt("lowerBound", in: obj),
              let upper = try parseOptionalInt("upperBound", in: obj) else {
            throw .invalidParams("layerRange requires integer lowerBound and upperBound")
        }
        return HereticLayerRange(lowerBound: lower, upperBound: upper)
    }

    private static func parsePromptSuite(_ args: [String: Any]?) throws(MCPFailure) -> HereticPromptSuite {
        guard let raw = MCPArguments.present("promptSuite", in: args) else {
            throw .invalidParams("Missing required argument: promptSuite")
        }
        guard let obj = raw as? [String: Any] else {
            throw .invalidParams("promptSuite must be an object with targetPrompts, retainPrompts, and heldOutPrompts")
        }
        guard let targets = try parseOptionalStringArray("targetPrompts", in: obj),
              let retains = try parseOptionalStringArray("retainPrompts", in: obj),
              let heldOut = try parseOptionalStringArray("heldOutPrompts", in: obj) else {
            throw .invalidParams("promptSuite requires targetPrompts, retainPrompts, and heldOutPrompts string arrays")
        }
        return HereticPromptSuite(targetPrompts: targets, retainPrompts: retains, heldOutPrompts: heldOut)
    }
}

extension HereticMCPRequestParser {
    private static func parseIntArray(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> [Int] {
        guard let raw = MCPArguments.present(key, in: args) else {
            throw .invalidParams("Missing required argument: \(key)")
        }
        guard let list = raw as? [Any] else {
            throw .invalidParams("\(key) must be an array of integers")
        }
        var out: [Int] = []
        out.reserveCapacity(list.count)
        for item in list {
            guard !MCPArguments.isJSONBoolean(item), let value = item as? Int else {
                throw .invalidParams("\(key) entries must be integers")
            }
            out.append(value)
        }
        return out
    }

    private static func parseOptionalInt(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> Int? {
        guard let raw = MCPArguments.present(key, in: args) else { return nil }
        guard !MCPArguments.isJSONBoolean(raw), let value = raw as? Int else {
            throw .invalidParams("\(key) must be an integer")
        }
        return value
    }

    private static func parseOptionalUInt64(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> UInt64? {
        guard let raw = MCPArguments.present(key, in: args) else { return nil }
        guard !MCPArguments.isJSONBoolean(raw) else {
            throw .invalidParams("\(key) must be a non-negative integer")
        }
        if let value = raw as? UInt64 { return value }
        if let signed = raw as? Int, signed >= 0 { return UInt64(signed) }
        throw .invalidParams("\(key) must be a non-negative integer")
    }

    private static func parseOptionalStringArray(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> [String]? {
        guard let raw = MCPArguments.present(key, in: args) else { return nil }
        guard let list = raw as? [Any] else {
            throw .invalidParams("\(key) must be an array of strings")
        }
        var out: [String] = []
        out.reserveCapacity(list.count)
        for item in list {
            guard let text = item as? String else {
                throw .invalidParams("\(key) entries must be strings")
            }
            out.append(text)
        }
        return out
    }

    private static func parseOptionalDoubleArray(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> [Double]? {
        guard let raw = MCPArguments.present(key, in: args) else { return nil }
        guard let list = raw as? [Any] else {
            throw .invalidParams("\(key) must be an array of finite numbers")
        }
        var out: [Double] = []
        out.reserveCapacity(list.count)
        for item in list {
            guard !MCPArguments.isJSONBoolean(item),
                  let value = (item as? Double) ?? (item as? Int).map(Double.init),
                  value.isFinite else {
                throw .invalidParams("\(key) entries must be finite numbers")
            }
            out.append(value)
        }
        return out
    }
}

extension MCPToolCatalog {
    static let hereticDescriptors: [MCPToolDescriptor] = HereticMCPTool.allCases.map {
        MCPToolDescriptor(name: $0.rawValue, description: $0.summary, inputSchema: $0.inputSchema)
    }
}

extension MCPServer {
    func runHereticTool(_ tool: HereticMCPTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .hereticParetoAbliterate:
            try await handleHereticParetoAbliterate(args, allowedRoots: harnessRoots + adapterAllowedRoots)
        }
    }

    func handleHereticParetoAbliterate(
        _ args: [String: Any]?,
        allowedRoots: [URL]
    ) async throws(MCPFailure) -> ToolResult {
        let request = try HereticMCPRequestParser.parse(args, allowedRoots: allowedRoots)
        do throws(BasaltError) {
            let response = try await orchestrator.researchIfIdle { model throws(BasaltError) in
                try await ResearchCall.lab(model).runHereticParetoAbliterate(
                    request,
                    allowedOutputRoots: allowedRoots
                )
            }
            await orchestrator.telemetry.recordIntervention(
                InterventionTelemetryEvent(kind: HereticMCPTool.hereticParetoAbliterate.rawValue)
            )
            return .json(HereticMCPResponse(response: response))
        } catch {
            throw MCPFailure(error)
        }
    }
}
