@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCore
import Foundation
import Testing

@Suite("Strata Wave 10 #546 ConvertModelSheet Visual Parity", .serialized)
struct StrataWave10VisualTests {
    @MainActor
    @Test("ConvertModelSheet renders Strata S_K + .strata container in Light, Dark, and Russian")
    func renderStrataConvertModelSheet() throws {
        var state = LibraryState()
        state.models = [LibraryModel(id: "ISTA-DASLab/Qwen3.8-Flash-Next", sizeBytes: 28_000_000_000, isLoaded: false)]
        var draft = ConversionDraft(sourceId: state.models[0].id, sourceBytes: 28_000_000_000)
        draft.family = .strataSK
        draft.strataBPW = 3.25
        draft.containerFormat = .strata
        draft.refreshSuggestedOutputId()
        #expect(draft.resolvedTarget == .strataSK(bpw: 3.25))
        #expect(draft.outputId.hasSuffix("-strata"))
        state.convertDraft = draft

        let env = LibraryEnvironment(client: { nil }, savePending: { _ in })
        let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(env))
        let outDir = ProcessInfo.processInfo.environment["BASALT_SAVE_GUI_1478"].map { URL(fileURLWithPath: $0) }
        if let outDir { try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true) }

        for variant in [TraitVariant.lightStandard, .darkStandard, .darkRussian] {
            let bmp = try OffscreenSceneRenderer.render(
                ConvertModelSheet(store: store),
                spec: .init(id: .libraryMixed, width: 580, height: 630),
                variant: variant
            )
            #expect(bmp.width == 1_160 && !bmp.png.isEmpty)
            if let outDir {
                try bmp.png.write(
                    to: outDir.appending(component: "gui_1478_convert_strata__\(variant.slug).png"),
                    options: .atomic
                )
            }
        }
    }
}
