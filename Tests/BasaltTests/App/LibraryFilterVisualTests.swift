import BasaltAppCore
import BasaltCore
import Foundation
import SwiftUI
import Testing
@testable import BasaltApp

@Suite("Library filter panels in English and Russian (#1775)", .serialized)
struct LibraryFilterVisualTests {
    @MainActor
    @Test
    func renderLibraryFilters() throws {
        var state = LibraryState()
        let id = "mlx-community/Gemma-4-12B-it-4bit"
        state.models = [LibraryModel(id: id, sizeBytes: 6_891_245_568, isLoaded: true)]
        var fields = ModelFilterRawInput()
        fields.search = "Gemma"
        fields.bits = "<=4"
        fields.direction = "asc"
        fields.sort = "size"
        _ = LibraryReducer.reduce(&state, .setFilters(.local, fields))
        _ = LibraryReducer.reduce(&state, .matchedLocal(fields, [id]))
        fields = .init()
        fields.params = "12B..7B"
        _ = LibraryReducer.reduce(&state, .setFilters(.hub, fields))
        let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: { _ in .none })
        let russianLight = TraitVariant(scheme: .light, localeIdentifier: "ru_RU")
        for variant in [TraitVariant.lightStandard, .darkStandard, russianLight, .darkRussian] {
            let library = try OffscreenSceneRenderer.render(
                LibraryView(store: store), spec: .init(id: .libraryMixed, width: 720, height: 480), variant: variant)
            #expect(library.width == 1_440 && library.height == 960 && !library.png.isEmpty)
            let local = try panel(store, scope: .local, variant: variant)
            let hub = try panel(store, scope: .hub, variant: variant)
            #expect(hub != local)
        }
    }

    @MainActor
    private func panel(_ store: LibraryStore, scope: LibraryFilterScope, variant: TraitVariant) throws -> Data {
        let rendered = try OffscreenSceneRenderer.render(
            LibraryFilterEditor(store: store, scope: scope),
            spec: .init(id: .libraryMixed, width: 414, height: 508), variant: variant)
        #expect(rendered.width == 828 && rendered.height == 1_016 && !rendered.png.isEmpty)
        return rendered.png
    }
}
