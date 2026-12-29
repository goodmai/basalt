import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Compose 2.3 cutscene graph")
struct CutsceneComposeGraphTests {
    @Test(arguments: ComposeProfileCatalog.cutsceneVideoPresets)
    func graphProfiles(_ preset: CutsceneVideoComposePreset) throws {
        let parsed = try ComposeFile.parse(preset.graphYAML, file: preset.id)
        #expect(parsed.version == 2 && parsed.schemaMinorVersion == 3)
        #expect(!parsed.hasPipeline)
        #expect(parsed.answer == "director")
        #expect(parsed.issues.isEmpty)
        #expect(parsed.unservedMediaModels == ["video_flf2v"])
        let config = try #require(parsed.cutsceneGraph)
        #expect(config.master.steps == preset.schedule.imageSteps)
        #expect(config.segments.frames == preset.frames)
        #expect(config.segments.interpolate.ensemble == preset.mastering.rifeEnsemble)
        #expect(config.segments.lora == (preset.id == "cutscene-48gb-studio" ? "lightx2v_8step" : nil))
        let encoded = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(CutsceneVideoComposeSpec.self, from: encoded)
        #expect(decoded == config)
        let graph = try decoded.sceneGraph(sceneID: parsed.name, memoryProfile: .default64GB, postProcess: .init())
        #expect(graph.outputDirectory == "scenes/scene_ai")
        #expect(graph.motionGate.seedStride == 1_009)
        #expect(graph.mastering.outputWidth == (preset.mastering.targetResolution > 1_920 ? 3_840 : 1_920))
        #expect(graph.edges.map(\.mode) == [
            .flf2vLoop, .flf2vTransition, .flf2vLoop, .flf2vTransition, .flf2vLoop, .flf2vTransition, .i2vCrossfade,
        ])
        #expect(graph.edges.map(\.startState) == ["sunny", "sunny", "golden", "golden", "night", "night", "storm"])
        #expect(graph.edges.map(\.endState) == ["sunny", "golden", "golden", "night", "night", "storm", "storm"])
        let plan = try CutsceneGraphValidator.planTimeline(graph)
        #expect(plan.totalFrames == 7 * (preset.frames - 1) * preset.mastering.rifeFactor)
        #expect(plan.timebase == preset.fps)
        #expect(plan.segments.last?.endTick == plan.totalFrames)
    }

    @Test(arguments: ["16gb", "24gb", "48gb", "96gb"])
    func yamlFixtures(_ tier: String) throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let url = root.appending(path: "docs/examples/compose/v2.3/cutscene-video-\(tier).yaml")
        let yaml = try String(contentsOf: url, encoding: .utf8)
        let preset = try #require(ComposeProfileCatalog.cutsceneVideoPresets.first { $0.tier.rawValue == tier })
        #expect(yaml == preset.graphYAML + "\n")
        let spec = try ComposeFile.parse(yaml, file: url.path)
        #expect(spec.name == preset.id)
        #expect(spec.models["interpolator"]?.keep == (tier == "96gb" ? .resident : .onDemand))
        let legacy = try ComposeFile.parse(preset.yaml, file: preset.id)
        #expect(legacy.schemaMinorVersion == 2 && legacy.cutsceneGraph == nil)
    }

    @Test func selectorValidationSurvivesDirectDecoding() throws {
        let preset = try #require(ComposeProfileCatalog.cutsceneVideoPresets.first)
        let parsed = try ComposeFile.parse(preset.graphYAML, file: preset.id)
        let config = try #require(parsed.cutsceneGraph)
        let encoded = try JSONEncoder().encode(config)
        let json = String(decoding: encoded, as: UTF8.self).replacingOccurrences(of: "roi_motion_mae", with: "bogus")
        let decoded = try JSONDecoder().decode(CutsceneVideoComposeSpec.self, from: Data(json.utf8))
        #expect(throws: BasaltError.self) {
            _ = try decoded.sceneGraph(sceneID: parsed.name, memoryProfile: .default64GB, postProcess: .init())
        }
    }

    @Test func areaDownsampleAllowsAnUnchangedAxis() throws {
        let preset = try #require(ComposeProfileCatalog.cutsceneVideoPresets.first { $0.tier == .gb24 })
        let yaml = preset.graphYAML.replacingOccurrences(of: "1280x720", with: "480x272")
        let parsed = try ComposeFile.parse(yaml, file: preset.id)
        let config = try #require(parsed.cutsceneGraph)
        let spec = try config.sceneGraph(sceneID: parsed.name, memoryProfile: .default64GB, postProcess: .init())
        #expect(spec.width * spec.mastering.upscaleFactor == spec.mastering.outputWidth)
        #expect(spec.height * spec.mastering.upscaleFactor > spec.mastering.outputHeight)
    }

    @Test func invalidFieldsDoNotFallBackToPipeline() throws {
        let preset = try #require(ComposeProfileCatalog.cutsceneVideoPresets.first { $0.tier == .gb24 })
        let cases = [
            ("version: \"2.3\"", "version: \"2.2\""),
            ("stage2_overlay_inpaint:", "stage2_inpaint:"),
            ("min_mae: 0.012", "min_mae: 0.18"),
            ("max_mae: 0.18", "max_mae: .nan"),
            ("denoise: 0.28", "denoise: 1.01"),
            ("seed_stride: 1009", "seed_stride: -1"),
            ("seed_stride: 1009", "seed_stride: 18446744073709551616"),
            ("manifest: scene.json", "manifest: ../scene.json"),
            ("scenes/scene_ai", "../escape"),
            ("frames: 81", "frames: 9223372036854775805"),
            ("gop_size: 15", "gop_size: 0"),
            ("b_frames: 0", "b_frames: 1"),
            ("1280x720", "1279x720"),
            ("1280x720", "464x720"),
            ("1280x720", "1280x256"),
            ("1344x768", "0x768"),
            ("tile_grid: 2x2", "tile_grid: 2x0"),
            ("blend: multiply", "blend: screen"),
            ("loop: flf2v_self", "loop: broken"),
            ("interpolate:", "interp:"),
            ("chaotic_states: [storm]", "chaotic_states: [absent]"),
            ("[sunny, golden, night, storm]", "[sunny, sunny, storm]"),
            ("model: interpolator", "model: absent"),
        ]
        for (original, replacement) in cases {
            let input = preset.graphYAML.replacingOccurrences(of: original, with: replacement)
            try #require(input != preset.graphYAML)
            do {
                _ = try ComposeFile.parse(input, file: "invalid.yaml")
                Issue.record("Accepted \(replacement)")
            } catch ServeConfigError.invalid(_, let issues) {
                #expect(issues.contains { $0.path.hasPrefix("cutscene_graph") }, "Missing path for \(replacement)")
            }
        }
    }

    @Test func duplicateStepsAreRejectedDuringYAMLParsing() throws {
        let preset = try #require(ComposeProfileCatalog.cutsceneVideoPresets.first { $0.tier == .gb24 })
        let input = preset.graphYAML.replacingOccurrences(of: "steps: 8\n    vae_tiling", with: "steps: 8\n    steps: 9\n    vae_tiling")
        try #require(input != preset.graphYAML)
        do {
            _ = try ComposeFile.parse(input, file: "duplicate.yaml")
            Issue.record("Accepted duplicate steps")
        } catch ServeConfigError.unreadable(let file, let reason) {
            #expect(file == "duplicate.yaml")
            #expect(reason.contains("duplicat") && reason.contains("'steps'"))
        }
    }

    @Test func schemaRequiresAllStagesAndAllowsAnOptionalAdapter() throws {
        let object = try JSONSerialization.jsonObject(with: Data(ComposeSchema.jsonSchema.utf8))
        let schema = try #require(object as? [String: Any])
        let definitions = try #require(schema["$defs"] as? [String: [String: Any]])
        let graph = try #require(definitions["cutscene_graph"]?["required"] as? [String])
        #expect(graph == [
            "output_dir", "stage1_master", "stage2_overlay_inpaint", "stage3_keyframes",
            "stage4_segments", "stage5_mastering",
        ])
        let segments = try #require(definitions["cutscene_segments"]?["required"] as? [String])
        #expect(!segments.contains("lora") && segments.contains("quality_gate"))
        #expect(definitions["root"]?["then"] != nil)
    }
}
