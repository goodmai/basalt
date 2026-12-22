@testable import BasaltApp
import BasaltAppCore
import BasaltCore
import Foundation
import Testing

@Suite("Wave 17 Studio, Pro, and Labs visual renders (#1597)", .serialized)
@MainActor
struct Wave17StudioVisualTests {
    nonisolated static let lightRussian = TraitVariant(scheme: .light, localeIdentifier: "ru_RU")

    static var exportDirectory: URL? {
        guard let raw = ProcessInfo.processInfo.environment["BASALT_WAVE17_VISUAL_DIR"], !raw.isEmpty else {
            return nil
        }
        return URL(fileURLWithPath: raw)
    }

    @Test("All five Wave 17 views render cleanly in Light, Dark, Light RU, and Dark RU",
          arguments: [TraitVariant.lightStandard, TraitVariant.darkStandard, Self.lightRussian, TraitVariant.darkRussian])
    func renderWave17Views(variant: TraitVariant) async throws {
        let dir = Self.exportDirectory
        if let dir {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try renderFineTuning(variant: variant, exportDir: dir)
        try renderDistillAndCompose(variant: variant, exportDir: dir)
        try renderProWorkstation(variant: variant, exportDir: dir)
        try renderLabs(variant: variant, exportDir: dir)
        try await renderBenchmarkHistory(variant: variant, exportDir: dir)
    }

    private func checkComposeToolbar(_ image: RenderedBitmap, variant: TraitVariant) throws {
        try #require(image.width == 1920 && image.height == 1360)
        let pixels = image.rgba
        try #require(pixels.count == image.width * image.height * 4)
        var destructive = 0
        for y in 1104..<1164 {
            for x in 560..<912 {
                let offset = (y * image.width + x) * 4
                let red = Int(pixels[offset])
                if red > max(Int(pixels[offset + 1]), Int(pixels[offset + 2])) + 64 { destructive += 1 }
            }
        }
        #expect(destructive > 32, "Compose delete action \(variant.slug)")
        let symbols = (0..<6).map { (29 + 43 * $0)..<(71 + 43 * $0) }
        let titles = 510..<930
        for region in symbols + [titles] {
            var foreground = 0
            for y in 268..<324 {
                for x in (2 * region.lowerBound)..<(2 * region.upperBound) {
                    let i = (y * image.width + x) * 4
                    let luma = (3 * Int(pixels[i]) + 6 * Int(pixels[i + 1]) + Int(pixels[i + 2])) / 10
                    if variant.scheme == .dark ? luma > 160 : luma < 110 { foreground += 1 }
                }
            }
            #expect(foreground > 32, "Compose toolbar \(variant.slug) at \(region)")
        }
    }

    private func writePNGIfRequested(_ bitmap: RenderedBitmap, name: String, exportDir: URL?) throws {
        #expect(bitmap.width > 0 && bitmap.height > 0)
        guard let exportDir else { return }
        try bitmap.png.write(to: exportDir.appending(component: "\(name).png"), options: .atomic)
    }

    private func renderFineTuning(variant: TraitVariant, exportDir: URL?) throws {
        var state = FineTuningStudioState(workspaceMode: .advanced)
        state.remoteSubmissionAvailable = false
        let store = Store(state, reduce: FineTuningStudioReducer.reduce, handle: { _ in .none })
        let spec = VisualSceneSpec(id: VisualSceneID("wave17.finetune"), width: 920, height: 680, scale: 2)
        let bitmap = try OffscreenSceneRenderer.render(FineTuningStudioView(store: store), spec: spec, variant: variant)
        try writePNGIfRequested(bitmap, name: "wave17_finetune__\(variant.slug)", exportDir: exportDir)
    }

    private func renderDistillAndCompose(variant: TraitVariant, exportDir: URL?) throws {
        let client = ComposeBlockBuilderClient(
            syncColab: { _ in DiLoCoRemoteStatus(phase: .localInnerLoop) },
            promotePreset: { _ in },
            exportYAML: { _ in }
        )
        let store = Store(
            ComposeBlockBuilderState(mode: .advanced, selectedTab: .composeBuilder, remoteActionsAvailable: false),
            reduce: ComposeBlockBuilderReducer.reduce,
            handle: ComposeBlockBuilderReducer.handler(client: client)
        )
        let spec = VisualSceneSpec(id: VisualSceneID("wave17.distill"), width: 960, height: 680, scale: 2)
        let bitmap = try OffscreenSceneRenderer.render(
            DistillationAndComposeStudioView(store: store),
            spec: spec,
            variant: variant
        )
        try writePNGIfRequested(bitmap, name: "wave17_distill__\(variant.slug)", exportDir: exportDir)
        try checkComposeToolbar(bitmap, variant: variant)
    }

    private func renderProWorkstation(variant: TraitVariant, exportDir: URL?) throws {
        var state = ProWorkstationState(mode: .pro)
        state.remoteOperationsAvailable = false
        state.problemKey = "pro.error.backend_unavailable"
        let store = Store(state, reduce: ProWorkstationReducer.reduce, handle: { _ in .none })
        let spec = VisualSceneSpec(id: VisualSceneID("wave17.pro"), width: 960, height: 680, scale: 2)
        let bitmap = try OffscreenSceneRenderer.render(ProWorkstationView(store: store), spec: spec, variant: variant)
        try writePNGIfRequested(bitmap, name: "wave17_pro__\(variant.slug)", exportDir: exportDir)
    }

    private func renderBenchmarkHistory(variant: TraitVariant, exportDir: URL?) async throws {
        let history = try await BasaltAppBenchmarkHistoryTests.populated()
        let spec = VisualSceneSpec(id: VisualSceneID("wave17.history"), width: 720, height: 560, scale: 2)
        let bitmap = try OffscreenSceneRenderer.render(
            BenchmarkHistoryPanel(history: history, refresh: {}),
            spec: spec,
            variant: variant
        )
        try writePNGIfRequested(bitmap, name: "wave17_history__\(variant.slug)", exportDir: exportDir)
        let measured = try await BasaltAppBenchmarkHistoryTests.populated(measured: true)
        let frontier = try OffscreenSceneRenderer.render(
            BenchmarkHistoryPanel(history: measured, refresh: {}),
            spec: VisualSceneSpec(id: VisualSceneID("wave17.frontier"), width: 620, height: 1280, scale: 2),
            variant: variant
        )
        try writePNGIfRequested(frontier, name: "wave17_frontier__\(variant.slug)", exportDir: exportDir)
    }

    private func renderLabs(variant: TraitVariant, exportDir: URL?) throws {
        let store = Store(
            LabsQuestState(mode: .labs),
            reduce: LabsQuestReducer.reduce,
            handle: LabsQuestReducer.localHandler()
        )
        store.send(.createSnapshot(id: "snap-1", label: "labs.snapshot.checkpoint"))
        let spec = VisualSceneSpec(id: VisualSceneID("wave17.labs"), width: 920, height: 680, scale: 2)
        let bitmap = try OffscreenSceneRenderer.render(LabsInteractiveView(store: store), spec: spec, variant: variant)
        try writePNGIfRequested(bitmap, name: "wave17_labs__\(variant.slug)", exportDir: exportDir)
    }
}
