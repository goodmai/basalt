import BasaltCore
import Foundation

public enum LibraryFilterScope: Sendable, Equatable {
    case local, hub
}

public struct LibraryFilter: Sendable, Equatable {
    public let fields: ModelFilterRawInput
    public let query: ModelFilterQuery
    public let validationError: ModelFilterValidationError?
    public internal(set) var isSearching = false
    public internal(set) var requestFailed = false
    public internal(set) var hasNoMatches = false

    public init(_ fields: ModelFilterRawInput = .init()) {
        self.fields = fields
        do {
            query = try fields.build()
            validationError = nil
        } catch {
            query = ModelFilterQuery()
            validationError = error
        }
    }
}

extension LibraryState {
    public var visibleModels: [LibraryModel] {
        guard localFilter.validationError == nil else { return [] }
        let query = localFilter.query
        guard query.hasAnyCriteria else { return models }
        if let filteredIDs {
            let byID = Dictionary(models.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
            return filteredIDs.compactMap { byID[$0] }
        }
        var preview = query
        preview.fitsRAM = false
        let candidates = query.fitsRAM ? models.filter { fits[$0.id]?.fits == true } : models
        return ModelFilterMatcher.filterAndSort(candidates, by: preview, facets: \.facets)
    }

    var trimmedSearch: String { searchQuery.trimmingCharacters(in: .whitespacesAndNewlines) }

    mutating func refreshLocalFilter() -> [LibraryEffect] {
        filteredIDs = nil
        localFilter.requestFailed = false
        localFilter.isSearching = localFilter.query.hasAnyCriteria
        return localFilter.isSearching ? [.matchLocal(localFilter.fields)] : []
    }

    mutating func refreshHub() -> [LibraryEffect] {
        let term = trimmedSearch
        hubFilter.requestFailed = false
        hubFilter.hasNoMatches = false
        hubFilter.isSearching = hubFilter.validationError == nil && !LibraryReducer.isRepoID(term)
            && (term.count >= 2 || hubFilter.query.hasAnyCriteria)
        guard hubFilter.isSearching else { return [.cancelHubSearch] }
        return [.searchHub(term, hubFilter.fields)]
    }
}

extension LibraryReducer {
    static func reduceFilters(_ state: inout LibraryState, _ action: LibraryAction) -> [LibraryEffect] {
        switch action {
        case .setFilters(.local, let fields):
            state.localFilter = LibraryFilter(fields)
            let effect = state.refreshLocalFilter()
            return effect.isEmpty ? [.cancelLocalFilter] : effect
        case .matchedLocal(let fields, let ids):
            guard state.localFilter.isSearching, state.localFilter.fields == fields else { return [] }
            var seen: Set<String> = []
            state.filteredIDs = ids?.filter { seen.insert($0).inserted }
            state.localFilter.isSearching = false
            state.localFilter.requestFailed = ids == nil
        case .setFilters(.hub, let fields):
            state.hubFilter = LibraryFilter(fields)
            state.hubSuggestions = []
            return state.refreshHub()
        case .searchQueryChanged(let raw):
            if raw.trimmingCharacters(in: .whitespacesAndNewlines) != state.trimmedSearch {
                state.hubSuggestions = []
            }
            state.searchQuery = raw
            return state.refreshHub()
        case .hubSuggestionsLoaded(let query, let items, let fields):
            guard state.hubFilter.isSearching, state.trimmedSearch == query,
                  state.hubFilter.fields == fields else { return [] }
            state.hubFilter.isSearching = false
            state.hubFilter.requestFailed = items == nil
            state.hubFilter.hasNoMatches = items?.isEmpty == true
            state.hubSuggestions = items ?? []
        default:
            break
        }
        return []
    }
}
