import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct DatasetsCatalogResponse: Sendable, Codable, Equatable {
    package let entries: [CorpusCatalogEntry]
    package let totalCount: Int
    package let availableCount: Int
    package let unavailableCount: Int
    package let unavailableAdapterReason: String

    package init(entries: [CorpusCatalogEntry]) {
        self.entries = entries
        self.totalCount = entries.count
        self.availableCount = entries.filter(\.available).count
        self.unavailableCount = entries.count - availableCount
        self.unavailableAdapterReason = CorpusAdapterKind.unavailablePortalReason
    }
}

package struct DatasetsInspectRequest: Sendable, Codable, Equatable {
    package let mix: CorpusMixRequest
    package let maxPreviewRows: Int?

    package init(mix: CorpusMixRequest, maxPreviewRows: Int? = nil) {
        self.mix = mix
        self.maxPreviewRows = maxPreviewRows
    }
}

package struct DatasetsCatalogController: Sendable {
    package static let maxBodyBytes = 128 * 1024
    private let masterKeyConfigured: Bool
    private let masterPrincipalID: String
    private let host: any CorpusExecutionHost
    private let catalog: [CorpusCatalogEntry]
    private let accountActive: @Sendable (String) async -> Bool

    package init(
        masterKey: String?,
        host: any CorpusExecutionHost = UnavailableCorpusExecutionHost(),
        catalog: [CorpusCatalogEntry] = GlobalCorpusCatalog.entries,
        accountActive: @escaping @Sendable (String) async -> Bool = { _ in true }
    ) {
        let trimmed = masterKey?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        self.masterKeyConfigured = !trimmed.isEmpty
        self.masterPrincipalID = trimmed.isEmpty ? "" : CanonicalManifestDigest.sha256Hex(of: Data(trimmed.utf8))
        self.host = host
        self.catalog = catalog
        self.accountActive = accountActive
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/datasets/catalog") { request, _ in await handleCatalog(request) }
        group.post("/datasets/mix/validate") { request, _ in await handleValidateMix(request) }
        group.post("/datasets/inspect") { request, _ in await handleInspect(request) }
    }

    private func guardRequest(_ request: Request) async -> Response? {
        guard masterKeyConfigured else {
            return Self.errorResponse(.unauthorized, "unauthorized")
        }
        guard let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] else {
            return Self.errorResponse(.unauthorized, "unauthorized")
        }
        guard rateKey == "master" else {
            return Self.errorResponse(.forbidden, "forbidden")
        }
        guard RequestGuardMiddleware.allowsBrowser(request) else {
            return Self.errorResponse(.forbidden, "forbidden")
        }
        guard !masterPrincipalID.isEmpty, await accountActive(masterPrincipalID) else {
            return Self.errorResponse(.forbidden, "account_revoked")
        }
        return nil
    }

    private func handleCatalog(_ request: Request) async -> Response {
        if let rejected = await guardRequest(request) { return rejected }
        do {
            let query = try parseCatalogQuery(request.uri.query)
            let filtered = GlobalCorpusCatalog.filter(query, in: catalog)
            return try WebAdminController.jsonResponse(.ok, DatasetsCatalogResponse(entries: filtered), cacheControl: "no-store")
        } catch {
            return Self.mapError(error)
        }
    }

    private func handleValidateMix(_ request: Request) async -> Response {
        if let rejected = await guardRequest(request) { return rejected }
        guard RequestGuardMiddleware.has(.applicationJson, request) else {
            return Self.errorResponse(.unsupportedMediaType, "json_required")
        }
        do {
            let buffer = try await request.body.collect(upTo: Self.maxBodyBytes)
            let payload = try JSONDecoder().decode(CorpusMixRequest.self, from: Data(buffer.readableBytesView))
            let validated = try CorpusMixValidator.validate(payload, catalog: catalog)
            return try WebAdminController.jsonResponse(.ok, validated, cacheControl: "no-store")
        } catch {
            return Self.mapError(error)
        }
    }

    private func handleInspect(_ request: Request) async -> Response {
        if let rejected = await guardRequest(request) { return rejected }
        guard RequestGuardMiddleware.has(.applicationJson, request) else {
            return Self.errorResponse(.unsupportedMediaType, "json_required")
        }
        do {
            let buffer = try await request.body.collect(upTo: Self.maxBodyBytes)
            let inspectReq = try JSONDecoder().decode(DatasetsInspectRequest.self, from: Data(buffer.readableBytesView))
            let validated = try CorpusMixValidator.validate(inspectReq.mix, catalog: catalog)
            let previewLimit = max(1, min(inspectReq.maxPreviewRows ?? 8, 64))
            let result = try await host.inspectMix(validated, maxPreviewRows: previewLimit)
            return try WebAdminController.jsonResponse(.ok, result, cacheControl: "no-store")
        } catch {
            return Self.mapError(error)
        }
    }

    private func parseCatalogQuery(_ rawQuery: String?) throws(BasaltError) -> CorpusCatalogQuery {
        var query = CorpusCatalogQuery()
        guard let rawQuery, !rawQuery.isEmpty else { return query }
        var components = URLComponents()
        components.percentEncodedQuery = rawQuery
        for item in components.queryItems ?? [] {
            let value = item.value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if value.isEmpty { continue }
            try applyQueryItem(name: item.name.lowercased(), value: value, to: &query)
        }
        return query
    }

    private func applyQueryItem(
        name: String,
        value: String,
        to query: inout CorpusCatalogQuery
    ) throws(BasaltError) {
        switch name {
        case "lang":
            guard let lang = CorpusLanguage(rawValue: value.lowercased()) else {
                throw .invalidRequestStructure(details: "invalid_lang:\(value)")
            }
            query.language = lang
        case "domain":
            guard let domain = CorpusDomain(rawValue: value.lowercased()) else {
                throw .invalidRequestStructure(details: "invalid_domain:\(value)")
            }
            query.domain = domain
        case "stage":
            guard let stage = CorpusStage(rawValue: value.lowercased()) else {
                throw .invalidRequestStructure(details: "invalid_stage:\(value)")
            }
            query.stage = stage
        case "platform":
            guard let platform = CorpusPlatform.allCases.first(where: { $0.rawValue.lowercased() == value.lowercased() }) else {
                throw .invalidRequestStructure(details: "invalid_platform:\(value)")
            }
            query.platform = platform
        case "commercial_only":
            query.commercialOnly = value.lowercased() == "true" || value == "1"
        case "available_only":
            query.availableOnly = value.lowercased() == "true" || value == "1"
        case "q":
            query.searchText = value
        default:
            break
        }
    }

    private static func mapError(_ error: any Error) -> Response {
        if let basalt = error as? BasaltError {
            return mapBasaltError(basalt)
        }
        if let httpError = error as? any HTTPResponseError, httpError.status == .contentTooLarge {
            return errorResponse(.contentTooLarge, "payload_too_large")
        }
        if error is DecodingError {
            return errorResponse(.badRequest, "invalid_json")
        }
        return errorResponse(.internalServerError, "server_error")
    }

    private static func mapBasaltError(_ error: BasaltError) -> Response {
        switch error {
        case .invalidRequestStructure(let details):
            if details.hasPrefix("corpusDrift") {
                return errorResponse(.conflict, "corpusDrift")
            }
            return errorResponse(.unprocessableContent, details)
        case .contextLengthExceeded:
            return errorResponse(.contentTooLarge, "payload_too_large")
        case .inferenceHardwareFailure(let reason) where reason.hasPrefix("hostUnavailable"):
            return errorResponse(.serviceUnavailable, "hostUnavailable")
        case .authenticationFailed:
            return errorResponse(.unauthorized, "unauthorized")
        default:
            return errorResponse(.internalServerError, "server_error")
        }
    }

    private static func errorResponse(_ status: HTTPResponse.Status, _ code: String) -> Response {
        var response = ProviderErrorResponse.response(status: status, message: code, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }
}
