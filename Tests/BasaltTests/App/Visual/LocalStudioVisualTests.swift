import BasaltCore
import Foundation
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore

@Suite("Native Studio keeps the same job across windows and modes", .serialized)
@MainActor
struct LocalStudioVisualTests {
    @Test("Narrow review and progress panels use the same live controls in both languages and appearances",
          arguments: [TraitVariant.lightStandard, .darkStandard, TraitVariant(scheme: .light, localeIdentifier: "ru_RU"), .darkRussian])
    func layout(variant: TraitVariant) throws {
        let fixture = try LocalStudioFixture()
        let review = fixture.prepared()
        var offline = fixture.running()
        offline.dispatch(.intent(.stop(generation: offline.generation)))
        offline.reply(.failure(.unavailable))
        var incomplete = fixture.inspectionState(fixture.preview())
        incomplete.dispatch(.intent(.validate))
        incomplete.reply(.validated(fixture.start.recipe.corpus))
        try render(review, variant, name: "review", height: 1150)
        try render(incomplete, variant, name: "missing-validation", height: 1250)
        try render(offline, variant, name: "reconnect", height: 520)
        try render(fixture.running(), variant, name: "progress", height: 480)
    }

    private func render(_ state: LocalStudioState, _ variant: TraitVariant, name: String, height: Int) throws {
        let store = Store(state, reduce: LocalStudioState.reduce, handle: { _ in .none })
        let spec = VisualSceneSpec(id: VisualSceneID("studio.local.\(name)"), width: 400, height: height)
        let bitmap = try OffscreenSceneRenderer.render(LocalStudioPanel(store: store), spec: spec, variant: variant)
        try #require(bitmap.width == 800 && bitmap.height == height * 2)
        if state.stage.canStop {
            let rgba = bitmap.rgba
            try #require(rgba.count == bitmap.width * bitmap.height * 4)
            var ink = 0
            for y in height..<bitmap.height {
                for x in 20..<460 {
                    let i = (y * bitmap.width + x) * 4
                    if Int(rgba[i]) > max(Int(rgba[i + 1]), Int(rgba[i + 2])) + 48 { ink += 1 }
                }
            }
            #expect(ink > 32, "Studio stop label \(name) \(variant.slug)")
        }
        if let directory = Wave17StudioVisualTests.exportDirectory {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try bitmap.png.write(to: directory.appending(component: spec.goldenFilename(for: variant)), options: .atomic)
        }
    }

    @Test("Reopening the live panel preserves the active job and a production preview leaves the chat alone")
    func workspace() throws {
        let model = try AppViewRenderTests.model()
        model.newConversation(mode: .advanced)
        let selection = try #require(model.selection)
        let owner = model.studioStores.localStudio
        let fixture = try LocalStudioFixture()
        model.studioStores.syncMode(.advanced)
        #expect(AppViewRenderTests.render(FineTuningStudioView(model: model)).width > 0)
        #expect(owner.running.isEmpty)
        owner.send(.bind(fixture.scope))
        owner.send(.model(model.model))
        owner.send(.intent(.inspect))
        owner.send(.response(owner.state.generation, .inspected(fixture.inspection)))
        owner.send(.intent(.validate))
        owner.send(.response(owner.state.generation, .validated(fixture.inspection.recipe.corpus)))
        owner.send(.intent(.start(generation: owner.state.generation, id: fixture.id)))
        let job = fixture.job(2, .running)
        owner.send(.response(owner.state.generation, .snapshot(job)))
        let generation = owner.state.generation
        #expect(owner.state.stage == .tracking(job, resumed: false))
        #expect(AppViewRenderTests.render(FineTuningStudioView(model: model)).width > 0)
        model.studioStores.syncMode(.simple)
        model.studioStores.syncMode(.pro)
        #expect(AppViewRenderTests.render(FineTuningStudioView(model: model)).width > 0)
        #expect(model.studioStores.localStudio === owner)
        #expect(owner.state.mode == .pro && owner.state.generation == generation)
        #expect(owner.state.stage.snapshot == job && model.selection == selection)
        owner.send(.bind(nil))
        #expect(owner.running.isEmpty)
    }
}
