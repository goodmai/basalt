import BasaltCore
import Foundation

extension LibraryClient {
    static func filterRequest(
        endpoint: EngineEndpoint, path: String, fields: ModelFilterRawInput
    ) throws -> URLRequest {
        let query = try fields.build()
        var request = endpoint.request(path)
        guard query.hasAnyCriteria else { return request }
        guard let url = request.url, var components = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            throw EngineError.malformed("Invalid model endpoint")
        }
        var items: [URLQueryItem] = []
        func add(_ key: String, _ value: String?) {
            guard let text = value?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else { return }
            items.append(URLQueryItem(name: key, value: text))
        }
        add("q", query.search)
        for value in fields.authors { add("author", value) }
        for value in fields.quantizations { add("quant", value) }
        add("bits", fields.bits)
        add("params", fields.params)
        add("size", fields.size)
        add("after", fields.after)
        add("before", fields.before)
        if query.fitsRAM { add("fits_ram", "true") }
        add("sort", fields.sort)
        add("direction", fields.direction)
        add("limit", query.limit.map(String.init))
        components.queryItems = items
        guard let filtered = components.url else { throw EngineError.malformed("Invalid model filters") }
        request.url = filtered
        return request
    }

    static func liveModels(
        _ fields: ModelFilterRawInput, endpoint: EngineEndpoint, session: URLSession
    ) async throws -> [LibraryModel] {
        let request = try filterRequest(endpoint: endpoint, path: "v1/models", fields: fields)
        let (data, response) = try await session.data(for: request)
        try EngineClient.check(response, data)
        return try models(data)
    }

    static func modelFacets(_ entry: [String: Any], id: String) -> ModelDescriptorFacets {
        var facets = ModelFacetExtractor.extract(id: id)
        if let author = entry["author"] as? String { facets.author = author }
        if let quant = entry["quantization"] as? String {
            facets.quantization = quant
            facets.quantizationAliases = entry["quantization_aliases"] as? [String] ?? [quant]
            facets.bitWidth = nil
        }
        if let bits = entry["bits"] as? Double { facets.bitWidth = bits }
        if let params = entry["parameter_billions"] as? Double { facets.parameterBillions = params }
        facets.sizeBytes = (entry["size_bytes"] as? NSNumber)?.int64Value
        if let modified = entry["modified_at"] as? String {
            facets.modifiedAt = try? ModelFilterParsers.parseDate(modified)
        }
        return facets
    }
}

extension LibraryEffects {
    static func filterEffect(_ effect: LibraryEffect, _ environment: LibraryEnvironment) -> EffectRun<LibraryAction> {
        switch effect {
        case .matchLocal(let fields):
            return .run(id: "library-filter") { send in
                do {
                    try await Task.sleep(for: .milliseconds(220))
                    guard let lookup = await environment.client()?.filteredModels, !Task.isCancelled else {
                        if !Task.isCancelled { await send(.matchedLocal(fields, nil)) }
                        return
                    }
                    let ids = try await lookup(fields).map(\.id)
                    if !Task.isCancelled { await send(.matchedLocal(fields, ids)) }
                } catch {
                    if !Task.isCancelled { await send(.matchedLocal(fields, nil)) }
                }
            }
        case .searchHub(let term, let fields):
            return .run(id: "hub-search") { send in
                let items = await hubMatches(term, fields: fields, client: environment.client())
                if !Task.isCancelled { await send(.hubSuggestionsLoaded(term, items, fields)) }
            }
        case .cancelHubSearch: return .cancel(id: "hub-search")
        default: return .cancel(id: "library-filter")
        }
    }

    private static func hubMatches(
        _ term: String, fields: ModelFilterRawInput, client: LibraryClient?
    ) async -> [HubModelSuggestion]? {
        guard let client, !Task.isCancelled else { return nil }
        if let lookup = client.filteredHub { return try? await lookup(term, 8, fields) }
        guard fields == .init() else { return nil }
        return try? await client.searchHub(term, 8)
    }
}
