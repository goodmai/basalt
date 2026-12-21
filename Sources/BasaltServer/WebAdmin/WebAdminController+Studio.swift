import BasaltCore
import Foundation
import Hummingbird
import HTTPTypes

extension WebAdminController {
    struct StudioValidationPayload: Codable, Sendable {
        let fineTuning: FineTuningResourceRequest?
        let corpus: CorpusSourceMix?
        let distillation: DistillationStudioConfig?
    }

    struct StudioValidationResponse: Codable, Sendable {
        let valid: Bool
        let estimate: FineTuningEstimate?
        let normalizedCorpus: CorpusSourceMix?
        let warnings: [String]
    }

    struct ComposeBlockCompilePayload: Codable, Sendable {
        let name: String
        let graph: ComposeBlockGraph
        let distillation: DistillationStudioConfig?
    }

    struct ComposeBlockCompileResponse: Codable, Sendable {
        let yaml: String
        let topologicalOrder: [String]
        let warnings: [String]
    }

    struct LabsCampaignSummary: Codable, Sendable {
        let id: String
        let titleKey: String
        let questCount: Int
        let totalXP: UInt64
    }

    struct LabsCampaignListResponse: Codable, Sendable {
        let campaigns: [LabsCampaignSummary]
        let totalQuests: Int
    }

    private static func validateStrictJSONObjectKeys(_ data: Data, allowed: Set<String>) -> Set<String>? {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        let keys = Set(object.keys)
        guard keys.isSubset(of: allowed) else { return nil }
        return keys
    }

    @Sendable
    func validateStudio(request: Request, context: BasicRequestContext) async throws -> Response {
        let path = "/admin/api/studio/validate"
        let data: Data
        do {
            data = try await Self.collectJSONBody(request)
        } catch let failure as WebAdminBodyFailure {
            return failure.response(path: path)
        }
        guard Self.validateStrictJSONObjectKeys(data, allowed: ["fineTuning", "corpus", "distillation"]) != nil else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Unknown or invalid keys in studio validation payload.",
                path: path
            )
        }
        guard let payload = try? JSONDecoder().decode(StudioValidationPayload.self, from: data) else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Invalid studio validation payload.", path: path)
        }
        guard payload.fineTuning != nil || payload.corpus != nil || payload.distillation != nil else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "At least one section (fineTuning, corpus, or distillation) is required.",
                path: path
            )
        }
        do {
            let estimate = try payload.fineTuning.map(FineTuningEstimator.estimate)
            let normalized = try payload.corpus?.validatedAndNormalized()
            try payload.distillation?.validate()
            let response = StudioValidationResponse(valid: true, estimate: estimate, normalizedCorpus: normalized, warnings: [])
            return try Self.jsonResponse(.ok, response, cacheControl: "no-store")
        } catch let error as FineTuningValidationError {
            return try Self.validationErrorResponse(
                message: error.localizedDescription,
                errors: [WebAdminFieldError(field: "fine_tuning", message: error.localizedDescription)]
            )
        } catch let error as DistillationStudioValidationError {
            return try Self.validationErrorResponse(
                message: "Invalid distillation configuration.",
                errors: [WebAdminFieldError(field: "distillation", message: "\(error)")]
            )
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: "Studio validation failed.", path: path)
        }
    }

    @Sendable
    func compileComposeBlocks(request: Request, context: BasicRequestContext) async throws -> Response {
        let path = "/admin/api/compose/blocks/compile"
        let data: Data
        do {
            data = try await Self.collectJSONBody(request)
        } catch let failure as WebAdminBodyFailure {
            return failure.response(path: path)
        }
        guard Self.validateStrictJSONObjectKeys(data, allowed: ["name", "graph", "distillation"]) != nil else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Unknown or invalid keys in compose blocks payload.",
                path: path
            )
        }
        guard let payload = try? JSONDecoder().decode(ComposeBlockCompilePayload.self, from: data) else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Invalid compose blocks payload.", path: path)
        }
        do {
            try payload.distillation?.validate()
            let ordered = try payload.graph.topologicalOrder().map(\.id)
            let yaml = try payload.graph.compileComposeV3YAML(name: payload.name, distillation: payload.distillation)
            let warnings = payload.graph.validate().warnings.map { "\($0)" }
            return try Self.jsonResponse(.ok, ComposeBlockCompileResponse(yaml: yaml, topologicalOrder: ordered, warnings: warnings), cacheControl: "no-store")
        } catch let error as ComposeBlockCompileError {
            return try Self.validationErrorResponse(
                message: "Compose block graph failed compilation.",
                errors: [WebAdminFieldError(field: "graph", message: "\(error)")]
            )
        } catch let error as DistillationStudioValidationError {
            return try Self.validationErrorResponse(
                message: "Invalid distillation configuration.",
                errors: [WebAdminFieldError(field: "distillation", message: "\(error)")]
            )
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: "Compose block compile failed.", path: path)
        }
    }

    @Sendable
    func listLabsCampaigns(request: Request, context: BasicRequestContext) async throws -> Response {
        let summaries = LabsCampaignID.allCases.map { campaign in
            let quests = LabsQuestCatalog.allQuests.filter { $0.campaign == campaign }
            let xp = quests.reduce(0) { $0 + $1.reward.xp }
            return LabsCampaignSummary(id: campaign.rawValue, titleKey: campaign.rawValue, questCount: quests.count, totalXP: xp)
        }
        return try Self.jsonResponse(.ok, LabsCampaignListResponse(campaigns: summaries, totalQuests: LabsQuestCatalog.allQuests.count), cacheControl: "no-store")
    }
}
