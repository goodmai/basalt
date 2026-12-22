@testable import BasaltApp
import BasaltAppCore
import BasaltCore
import Foundation
import SwiftUI
import Testing

@Suite("Compose source, replacement and live preview renders", .serialized)
@MainActor
struct ComposeYAMLVisualTests {
    nonisolated static let lightRussian = TraitVariant(scheme: .light, localeIdentifier: "ru_RU")

    @Test(arguments: [TraitVariant.lightStandard, TraitVariant.darkStandard, Self.lightRussian, TraitVariant.darkRussian])
    func draftAndServerResults(variant: TraitVariant) throws {
        var state = ComposeBlockBuilderState(mode: .pro, selectedTab: .composeBuilder, remoteActionsAvailable: false)
        let yaml = try state.graph.compileComposeV3YAML(name: "edited", distillation: state.distillation)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(yaml))
        let store = ComposeBlockBuilderStore(state, reduce: ComposeBlockBuilderReducer.reduce, handle: { _ in .none })
        try render(ComposeYAMLPanel(store: store, model: nil, workstation: true), id: "draft", variant: variant)
        let delta = ComposeYAMLDelta(before: state.compiledYAML, after: yaml)
        try #require(delta.changed)
        let review = ComposeReplacementPreview(delta: delta, hasOriginal: true) { Issue.record("Unexpected confirmation") }
        try render(review, id: "replacement", variant: variant)
        let error = ComposeReviewError(failure: .source(.invalid(line: 11, column: 7)))
        try render(error, id: "diagnostic", variant: variant)
        var diff = ComposeDiff()
        diff.added = ["a"]
        diff.kept = ["b"]
        diff.chat = "a"
        diff.restart = "model"
        try render(ComposePreviewOutcome(preview: ComposeBlockAPI.Preview(diff)), id: "restart", variant: variant)
        #expect(store.state.isEditingYAML && store.state.yamlDraft == yaml && store.state.pipelineName == state.pipelineName)
    }

    private func render(_ view: some View, id: String, variant: TraitVariant) throws {
        let spec = VisualSceneSpec(id: VisualSceneID("compose." + id), width: 660, height: 480, scale: 2)
        let bitmap = try OffscreenSceneRenderer.render(
            view.padding(16).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading),
            spec: spec, variant: variant
        )
        try #require(bitmap.width == 1320 && bitmap.height == 960)
        let bytes = bitmap.rgba
        try #require(bytes.count == bitmap.width * bitmap.height * 4)
        var ink = 0
        for offset in stride(from: 0, to: bytes.count, by: 4) {
            let luma = (3 * Int(bytes[offset]) + 6 * Int(bytes[offset + 1]) + Int(bytes[offset + 2])) / 10
            if variant.scheme == .dark ? luma > 160 : luma < 110 { ink += 1 }
        }
        #expect(ink > 64)
        guard let raw = ProcessInfo.processInfo.environment["BASALT_WAVE17_VISUAL_DIR"], !raw.isEmpty else { return }
        let directory = URL(fileURLWithPath: raw)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try bitmap.png.write(to: directory.appending(component: spec.goldenFilename(for: variant)), options: .atomic)
    }
}
