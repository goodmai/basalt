import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("W41-2 Cutscene video production Compose catalog, YAML examples and EN/RU L10n (#1805)")
struct W41CutsceneComposeCatalogTests {
    private static let expectedIDs = [
        "cutscene-16gb-edge",
        "cutscene-24gb-balanced",
        "cutscene-48gb-studio",
        "cutscene-96gb-master",
        "cutscene-wan22-compat",
    ]

    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    @Test("All 5 cutscene video presets exist in ComposeProfileCatalog with unique IDs and parse with zero issues")
    func allFiveCutsceneProfilesRegisterAndRoundTrip() throws {
        let presets = ComposeProfileCatalog.cutsceneVideoPresets
        let profiles = ComposeProfileCatalog.cutsceneVideoProfiles
        #expect(presets.map(\.id) == Self.expectedIDs)
        #expect(profiles.map(\.id) == Self.expectedIDs)
        #expect(Set(presets.map(\.id)).count == 5)
        #expect(ComposeProfileCatalog.cutsceneVideoYAML.count == 5)

        for preset in presets {
            let resolved = try #require(ComposeProfileCatalog.resolve(id: preset.id))
            #expect(resolved.id == preset.id)
            #expect(resolved.tier == preset.tier)
            #expect(resolved.archetype == .videoStudio)
            #expect(resolved.primaryModel == preset.models.videoFLF2V)
            #expect(abs(resolved.estimatedResidentGB - preset.estimatedPeakGB) < 1e-6)
            #expect(ComposeFile.bundled[preset.id] == preset.yaml)

            let parsed = try ComposeFile.parse(preset.yaml, file: "\(preset.id).yaml")
            let loaded = try ComposeFile.load(preset.id)
            #expect(parsed == loaded)
            #expect(parsed.version == 2 && parsed.schemaMinorVersion == 2)
            #expect(parsed.name == preset.id)
            #expect(parsed.memory == preset.memoryMode)
            #expect(parsed.issues.isEmpty, "Preset \(preset.id) had issues: \(parsed.issues)")
            #expect(parsed.answer == "director")
            #expect(parsed.video?.model == "video_flf2v")
            #expect(parsed.video?.vaeTiling == preset.vaeTiling)
            #expect(parsed.video?.frames == preset.frames)
            #expect(parsed.video?.fps == preset.fps)
            #expect(parsed.imagine?.chain == ["master_t2i", "reference_edit"])
            #expect(parsed.imagine?.decoderVia == "vae")
            #expect(parsed.imagine?.upscale?.model == "upscaler")
            #expect(parsed.imagine?.upscale?.targetResolution == preset.mastering.targetResolution)
            #expect(parsed.unservedMediaModels == ["video_flf2v"])
        }
    }

    @Test("Every cutscene preset enforces UMA peak ceiling, 96 GB master minimum, valid Basalt quant specs and VideoToolbox mastering policy")
    func tierBudgetsQuantsAndMasteringPolicy() throws {
        let ceilings: [String: (tier: ComposeMemoryTier, minRAM: Int, maxPeak: Double)] = [
            "cutscene-16gb-edge": (.gb16, 16, 13.0),
            "cutscene-24gb-balanced": (.gb24, 24, 20.0),
            "cutscene-48gb-studio": (.gb48, 48, 40.0),
            "cutscene-96gb-master": (.gb96, 96, 78.0),
            "cutscene-wan22-compat": (.gb48, 48, 40.0),
        ]

        for preset in ComposeProfileCatalog.cutsceneVideoPresets {
            let cap = try #require(ceilings[preset.id])
            #expect(preset.tier == cap.tier)
            #expect(preset.minMemoryGB == cap.minRAM)
            #expect(preset.estimatedPeakGB <= Double(preset.minMemoryGB))
            #expect(preset.estimatedPeakGB <= cap.maxPeak)
            #expect(preset.estimatedPeakGB <= preset.tier.workingSetGB)
            #expect(preset.mastering.rifeFactor == 2)
            #expect(preset.mastering.upscaleFactor == 4)
            #expect(preset.mastering.tileGrid == "2x2")
            #expect(preset.mastering.videoToolbox.bFrames == 0)
            #expect(preset.mastering.videoToolbox.gopSize == 15)

            for spec in preset.quants.allSpecs {
                _ = try QuantizationTarget.parse(spec)
            }
            #expect(ImageModelDescriptor.detect(identifier: preset.models.masterT2I).supportsMultiReferenceEdit || preset.id == "cutscene-wan22-compat")
            let videoDesc = VideoModelDescriptor.detect(identifier: preset.models.videoFLF2V)
            #expect(!videoDesc.isUnsupportedForExecution)
        }

        let master96 = try #require(ComposeProfileCatalog.cutsceneVideoPresets.first { $0.id == "cutscene-96gb-master" })
        #expect(master96.tier == .gb96 && master96.minMemoryGB == 96)
        #expect(master96.estimatedPeakGB > 64.0 && master96.estimatedPeakGB <= 78.0)
        #expect(master96.memoryMode == .resident && master96.executionMode == .resident)
        #expect(master96.quants.imageMaster == "fp8:e4m3" && master96.quants.videoFLF2V == "fp8:e4m3")
        #expect(master96.quants.postProcessPrecision == "dense:f16")

        let wan22 = try #require(ComposeProfileCatalog.cutsceneVideoPresets.first { $0.id == "cutscene-wan22-compat" })
        #expect(wan22.tier == .gb48 && wan22.minMemoryGB == 48)
        #expect(wan22.models.videoFLF2V.contains("Wan2.2") && wan22.models.videoFLF2V.contains("LightX2V"))
        #expect(wan22.quants.videoFLF2V == "macaq:mxfp4")

        let encoded = try JSONEncoder().encode(master96)
        let decoded = try JSONDecoder().decode(CutsceneVideoComposePreset.self, from: encoded)
        #expect(decoded == master96)
    }

    @Test("Bundled 24 GB and 48 GB cutscene YAML example files match catalog presets and parse cleanly across host RAM contexts")
    func exampleYAMLFilesParseCleanlyAndMatchPresets() throws {
        let pairs = [
            ("cutscene-video-24gb.yaml", "cutscene-24gb-balanced", PipelineMemory.sequential),
            ("cutscene-video-48gb.yaml", "cutscene-48gb-studio", PipelineMemory.auto),
        ]
        for (fileName, presetID, expectedMemory) in pairs {
            let url = Self.repoRoot.appending(path: "docs/examples/compose/\(fileName)")
            let yaml = try String(contentsOf: url, encoding: .utf8)
            let bundled = try #require(ComposeFile.bundled[presetID])
            #expect(yaml.trimmingCharacters(in: .whitespacesAndNewlines) == bundled.trimmingCharacters(in: .whitespacesAndNewlines))

            for memoryGB in [16.0, 24.0, 48.0, 96.0] {
                let spec = try ComposeFile.load(url.path, context: ComposeContext(memoryGB: memoryGB))
                #expect(spec.issues.isEmpty, "\(fileName) had issues at \(memoryGB) GB: \(spec.issues)")
                #expect(spec.name == presetID)
                #expect(spec.memory == expectedMemory)
                #expect(spec.video?.vaeTiling == true)
            }
        }
    }

    @Test("EN and RU Localizable.strings define matching cutscene video preset keys")
    func localizationKeysPresent() throws {
        let en = try #require(NSDictionary(contentsOf: Self.repoRoot.appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: Self.repoRoot.appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        for key in [
            "compose.preset.cutscene_video.title",
            "compose.preset.cutscene_video.summary",
            "compose.preset.cutscene_video.badge",
        ] {
            #expect(!(en[key] ?? "").isEmpty, "Missing EN key \(key)")
            #expect(!(ru[key] ?? "").isEmpty, "Missing RU key \(key)")
        }
    }
}
