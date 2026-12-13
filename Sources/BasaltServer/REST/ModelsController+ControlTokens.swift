import Foundation
import Hummingbird
import NIOCore
import BasaltCore

struct ControlTokensCatalogResponse: Sendable, Codable, Equatable {
    let modelId: String
    let activeFamily: String
    let families: [String]
    let tokenCount: Int
    let staticTokenCount: Int
    let dynamicTokenCount: Int
    let dynamicDiscoveredOnlyCount: Int
    let supportsFIM: Bool
    let fimTriplet: FIMTokenTriplet?
    let reasoningMode: String
    let policy: ControlTokenPolicy
    let tokens: [ResolvedControlTokenEntry]

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case activeFamily = "active_family"
        case families
        case tokenCount = "token_count"
        case staticTokenCount = "static_token_count"
        case dynamicTokenCount = "dynamic_token_count"
        case dynamicDiscoveredOnlyCount = "dynamic_discovered_only_count"
        case supportsFIM = "supports_fim"
        case fimTriplet = "fim_triplet"
        case reasoningMode = "reasoning_mode"
        case policy
        case tokens
    }
}

extension ModelsController {
    @Sendable
    func controlTokens(request: Request, context: BasicRequestContext) async throws -> Response {
        let loadedId = await orchestrator.currentModelId
        let catalog = await orchestrator.controlTokenCatalog
        let payload = ControlTokensCatalogResponse(
            modelId: loadedId.isEmpty ? defaultModelId : loadedId,
            activeFamily: catalog.activeFamily.rawValue,
            families: catalog.families.map(\.rawValue),
            tokenCount: catalog.entries.count,
            staticTokenCount: catalog.staticTokenCount,
            dynamicTokenCount: catalog.dynamicTokenCount,
            dynamicDiscoveredOnlyCount: catalog.dynamicDiscoveredOnlyCount,
            supportsFIM: catalog.fimTriplet != nil,
            fimTriplet: catalog.fimTriplet,
            reasoningMode: catalog.reasoningMode,
            policy: catalog.policy ?? .default,
            tokens: catalog.entries
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(payload)
        var buffer = ByteBuffer()
        buffer.writeBytes(data)
        return Response(
            status: .ok,
            headers: [.contentType: "application/json"],
            body: ResponseBody(byteBuffer: buffer)
        )
    }
}
