import Foundation
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Conversion planning bounds and source capabilities (#1780)")
struct GlimmerPlanBoundaryTests {
    @Test("Reject invalid budgets before converting to bytes")
    func budget() throws {
        let target = try QuantizationTarget.parse("mixed:3:4:64")
        let detected = DetectedSourceCheckpoint(
            format: "dense:bf16", effectiveBPW: 16, totalBytes: 64_000_000_000, requiresCanonicalDecode: false)
        for value in [Double.nan, .infinity, -.infinity, 0, -1, 1e-12, 1e300, Double(Int64.max) / 1e9] {
            #expect(ModelConversionRequest.budgetBytes(value) == nil)
            #expect(throws: BasaltError.self) {
                try UniversalModelConverter.plannedOutputBytes(detected, target: target, budgetGB: value)
            }
        }
        let bytes = try UniversalModelConverter.plannedOutputBytes(detected, target: target, budgetGB: 6.25)
        #expect(bytes == 6_250_000_000)
        #expect(try UniversalModelConverter.residentPeakBytes(bytes, calibrated: true) == 13_125_000_000)
        #expect(throws: BasaltError.self) {
            try UniversalModelConverter.residentPeakBytes(.max, calibrated: true)
        }
        let huge = DetectedSourceCheckpoint(
            format: "affine:4:64", effectiveBPW: 4, totalBytes: .max, requiresCanonicalDecode: true)
        #expect(UniversalModelConverter.denseCopyBytes(huge) == .max)
        #expect(throws: BasaltError.self) {
            try UniversalModelConverter.plannedOutputBytes(huge, target: .affine(bits: 8, groupSize: 64), budgetGB: nil)
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--to", "mixed:3:4:64", "--budget-gb", "1e300", "--out", "/tmp/out"])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--to", "affine:8:64", "--text-only", "--out", "/tmp/out"])
        }
    }

    @Test("A resolved conversion plan overrides the display name and preserves custom output IDs")
    func sourceAndTarget() throws {
        var draft = ConversionDraft(sourceId: "local/renamed", sourceBytes: 8_000_000_000)
        #expect(!draft.canExportTextOnly)
        var plan = ModelConversionPlan(
            sourceId: draft.sourceId, sourceFormat: "dense:bf16",
            target: draft.resolvedTarget.specString, supportsPVTune: true)
        let legacy = try JSONDecoder().decode(ModelConversionPlan.self, from: JSONEncoder().encode(plan))
        #expect(legacy.supportsTextOnly == nil)
        plan.supportsTextOnly = true
        draft.plan = try JSONDecoder().decode(ModelConversionPlan.self, from: JSONEncoder().encode(plan))
        #expect(draft.canExportTextOnly)
        draft.textOnly = true
        draft.outputId = "local/custom"
        draft.family = .dense
        let dense = draft.clampingBits()
        #expect(!dense.canExportTextOnly && !dense.toRequest().textOnly)
        #expect(dense.outputId == "local/custom")
        var named = ConversionDraft(sourceId: "local/glimmer", sourceBytes: 8_000_000_000)
        #expect(named.canExportTextOnly)
        named.textOnly = true
        named.refreshSuggestedOutputId()
        plan.sourceId = named.sourceId
        plan.supportsTextOnly = false
        named.plan = plan
        let checked = named.clampingBits()
        #expect(!checked.textOnly && !checked.outputId.contains("-text-only"))
    }
}

extension MuseGlimmerMACaQTests {
    @MainActor
    func verifyConvertModelSheetTextOnlyRender(draft: ConversionDraft) throws {
        var state = LibraryState()
        state.convertDraft = draft
        let env = LibraryEnvironment(client: { nil }, savePending: { _ in })
        let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(env))
        let outDir = ProcessInfo.processInfo.environment["BASALT_SAVE_GUI_546"].map { URL(fileURLWithPath: $0) }
        if let outDir { try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true) }
        for variant in [TraitVariant.lightStandard, .darkStandard, .darkRussian] {
            let rendered = try OffscreenSceneRenderer.render(
                ConvertModelSheet(store: store),
                spec: .init(id: .libraryMixed, width: 580, height: 670),
                variant: variant)
            #expect(rendered.width == 1_160 && !rendered.png.isEmpty)
            if let outDir {
                try rendered.png.write(to: outDir.appending(path: "glimmer_text__\(variant.slug).png"), options: .atomic)
                let output = try OffscreenSceneRenderer.render(
                    ConvertModelSheet(store: store).outputSection(draft).padding(20),
                    spec: .init(id: .libraryMixed, width: 560, height: 190),
                    variant: variant)
                try output.png.write(to: outDir.appending(path: "glimmer_output__\(variant.slug).png"), options: .atomic)
            }
        }
    }
}
