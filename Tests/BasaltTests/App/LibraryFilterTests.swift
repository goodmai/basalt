import BasaltCore
import Foundation
import Testing
@testable import BasaltAppCore
@testable import BasaltServer

@Suite("Library filters on this Mac and on the Hub (#1775)")
struct LibraryFilterTests {
    private func models() throws -> [LibraryModel] {
        let data = Data("""
        {"data":[
          {"display_name":"a/Orchid-BF16","size_bytes":3400,"bits":3.5,"quantization":"macaq",
           "quantization_aliases":["macaq","pv-macaq"],"author":"a","parameter_billions":4,
           "modified_at":"2026-03-04T20:54:01Z","is_loaded":true},
          {"display_name":"b/Juniper","size_bytes":2100,"bits":4,"quantization":"q4_k"},
          {"display_name":"c/Beech","size_bytes":1900,"bits":8,"quantization":"q8_0"}
        ]}
        """.utf8)
        return try LibraryClient.models(data)
    }

    @Test
    func previewUsesServerFacetsWithoutDiscardingTheLibrary() throws {
        let rows = try models()
        try #require(rows.count == 3)
        var state = LibraryState()
        _ = LibraryReducer.reduce(&state, .listed(rows))
        var fields = ModelFilterRawInput()
        fields.bits = "3..4"
        fields.sort = "size"
        fields.direction = "asc"
        let effects = LibraryReducer.reduce(&state, .setFilters(.local, fields))
        #expect(effects == [.matchLocal(fields)])
        #expect(state.visibleModels.map(\.id) == [rows[1].id, rows[0].id])
        #expect(state.localFilter.isSearching)
        _ = LibraryReducer.reduce(&state, .matchedLocal(fields, [rows[0].id, "d/gone", rows[0].id]))
        #expect(state.visibleModels == [rows[0]])
        #expect(!state.localFilter.isSearching)
        var narrowed = fields
        narrowed.quantizations = ["pv-macaq"]
        narrowed.params = "3B..5B"
        narrowed.after = "2026-03-04"
        _ = LibraryReducer.reduce(&state, .setFilters(.local, narrowed))
        _ = LibraryReducer.reduce(&state, .matchedLocal(fields, []))
        #expect(state.localFilter.isSearching)
        _ = LibraryReducer.reduce(&state, .matchedLocal(narrowed, nil))
        #expect(state.localFilter.requestFailed)
        #expect(state.visibleModels == [rows[0]])
        #expect(state.visibleModels.first?.isLoaded == true)
        #expect(state.models == rows)
    }

    @Test
    func localResetAndValidationCancelPendingWork() throws {
        var state = LibraryState()
        let rows = try models()
        _ = LibraryReducer.reduce(&state, .listed(rows))
        var valid = ModelFilterRawInput()
        valid.fitsRAM = true
        _ = LibraryReducer.reduce(&state, .setFilters(.local, valid))
        #expect(state.visibleModels.isEmpty)
        let fit = ModelFit(fits: true, level: "great", requiredBytes: 1200, availableBytes: 1500)
        _ = LibraryReducer.reduce(&state, .fitted("b/Juniper", fit))
        #expect(state.visibleModels.map(\.id) == ["b/Juniper"])
        _ = LibraryReducer.reduce(&state, .matchedLocal(valid, ["a/Orchid-BF16"]))
        #expect(state.visibleModels.map(\.id) == ["a/Orchid-BF16"])
        let refresh = LibraryReducer.reduce(&state, .listed(rows))
        #expect(refresh.contains(.matchLocal(valid)))
        #expect(state.visibleModels.map(\.id) == ["b/Juniper"])
        var bad = valid
        bad.bits = "4..2"
        #expect(LibraryReducer.reduce(&state, .setFilters(.local, bad)) == [.cancelLocalFilter])
        #expect(state.localFilter.validationError != nil)
        #expect(state.visibleModels.isEmpty)
        #expect(LibraryReducer.reduce(&state, .setFilters(.local, .init())) == [.cancelLocalFilter])
        _ = LibraryReducer.reduce(&state, .matchedLocal(valid, []))
        #expect(state.visibleModels == rows)
        #expect(state.fits["b/Juniper"] == fit)
    }

    @Test
    func suggestionsAreBoundToTextAndFilters() {
        var state = LibraryState()
        var fields = ModelFilterRawInput()
        fields.authors = ["org"]
        let items = [HubModelSuggestion(id: "org/item")]
        #expect(LibraryReducer.reduce(&state, .setFilters(.hub, fields)) == [.searchHub("", fields)])
        #expect(LibraryReducer.reduce(&state, .searchQueryChanged("  Qwen  ")) == [.searchHub("Qwen", fields)])
        _ = LibraryReducer.reduce(&state, .hubSuggestionsLoaded("", items, fields))
        _ = LibraryReducer.reduce(&state, .hubSuggestionsLoaded("Qwen", items))
        #expect(state.hubSuggestions.isEmpty)
        #expect(state.hubFilter.isSearching)
        _ = LibraryReducer.reduce(&state, .hubSuggestionsLoaded("Qwen", items, fields))
        #expect(state.hubSuggestions == items)
        #expect(!state.hubFilter.isSearching)
        var bad = fields
        bad.size = "bogus"
        #expect(LibraryReducer.reduce(&state, .setFilters(.hub, bad)) == [.cancelHubSearch])
        #expect(state.hubSuggestions.isEmpty)
        #expect(state.hubFilter.validationError != nil)
        #expect(LibraryReducer.reduce(&state, .setFilters(.hub, .init())) == [.searchHub("Qwen")])
        _ = LibraryReducer.reduce(&state, .hubSuggestionsLoaded("Qwen", nil))
        #expect(state.hubFilter.requestFailed)
        #expect(LibraryReducer.reduce(&state, .searchQueryChanged("org/model")) == [.cancelHubSearch])
        #expect(!state.hubFilter.requestFailed)
        #expect(state.localFilter == LibraryFilter())
    }

    @Test
    func downloadingCancelsEvenAnEmptyTextFilterRequest() {
        var state = LibraryState()
        var fields = ModelFilterRawInput()
        fields.bits = "<=4"
        _ = LibraryReducer.reduce(&state, .setFilters(.hub, fields))
        _ = LibraryReducer.reduce(&state, .hubSuggestionsLoaded("", [], fields))
        #expect(state.hubFilter.hasNoMatches)
        _ = LibraryReducer.reduce(&state, .setFilters(.hub, fields))
        #expect(LibraryReducer.reduce(&state, .download("org/file")).contains(.cancelHubSearch))
        _ = LibraryReducer.reduce(&state, .hubSuggestionsLoaded("", [.init(id: "org/file")], fields))
        #expect(state.hubSuggestions.isEmpty)
        #expect(state.hubFilter == LibraryFilter(fields))
    }

    @Test
    func bothRequestsRoundTripThroughTheRESTParser() throws {
        var fields = ModelFilterRawInput()
        fields.search = "бета α + test & #v2"
        fields.authors = ["a", "org,team"]
        fields.quantizations = ["q4_k", "pv-macaq"]
        fields.bits = "<=4.5"
        fields.params = "3B..30B"
        fields.size = "<=12GB"
        fields.after = "2025-03-01T22:34:11+01:00"
        fields.before = "2026-03-01"
        fields.fitsRAM = true
        fields.sort = "date"
        fields.direction = "desc"
        fields.limit = 8
        let expected = try fields.build()
        let endpoint = EngineEndpoint.loopback(port: 54321, token: nil)
        for path in ["v1/models", "v1/models/hub"] {
            let request = try LibraryClient.filterRequest(endpoint: endpoint, path: path, fields: fields)
            let url = try #require(request.url)
            let parts = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false))
            #expect(parts.path == "/\(path)")
            #expect(parts.fragment == nil)
            let parsed = try ModelRESTFilterParser.parse(queryString: parts.percentEncodedQuery)
            #expect(parsed == expected)
        }
    }
}
