import Foundation
import MLX
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("W56CutsceneGraphComposeTests", .serialized)
struct W56CutsceneGraphComposeTests {
    @Test("17-segment 4-weather graph covers all 4 self-loops, 12 directed transitions, and storm I2V+xfade variant with exact 1280x720x81@30fps geometry")
    func seventeenSegmentWeatherGraphCompleteness() throws {
        let config = try CutscenePipelineConfig().validated()
        let segments = config.stage4.segments
        #expect(segments.count == 17)
        #expect(Set(segments.map { $0.id }).count == 17)
        #expect(config.stage1.width == 1_344 && config.stage1.height == 768)
        #expect(abs(config.stage2.denoise - 0.28) < 1e-12 && config.stage2.blendMode == "multiply")
        #expect(config.stage3.states == [.sunny, .golden, .night, .storm])

        let loops = segments.filter { $0.isSelfLoop && $0.mode == .flf2vLoop }
        let transitions = segments.filter { !$0.isSelfLoop && $0.mode == .flf2vTransition }
        let stormXfade = segments.filter { $0.isStormCrossfadeVariant }
        #expect(loops.count == 4 && transitions.count == 12 && stormXfade.count == 1)
        #expect(stormXfade[0].id == CutsceneSegmentSpec.stormCrossfadeSegmentID)

        for seg in segments {
            #expect(seg.width == 1_280 && seg.height == 720 && seg.frames == 81 && seg.fps == 30)
            #expect(seg.emittedFrameCount == 160)
            #expect(abs(seg.durationSeconds - (160.0 / 30.0)) < 1e-12)
        }

        let plan = try CutsceneGraphExecutionPlanner.compile(config)
        #expect(plan.stages == CutscenePipelineStage.allCases)
        #expect(plan.isTopologicallyOrdered())
        #expect(plan.nodes(in: .stage1Master).count == 1)
        #expect(plan.nodes(in: .stage2OverlayInpaint).count == 1)
        #expect(plan.nodes(in: .stage3Keyframes).count == 4)
        #expect(plan.nodes(in: .stage4Segments).count == 17)
        #expect(plan.nodes(in: .stage5Mastering).count == 18)
        #expect(plan.totalEstimatedFrames == 17 * 160)
        #expect(plan.masteringTiles.upscaledDimensions == VideoDimensions(width: 5_120, height: 2_880))
        #expect(plan.masteringTiles.targetDimensions == VideoDimensions(width: 1_920, height: 1_080))
        #expect(CutsceneMasteringTilePlanner.verifyFullCoverage(plan.masteringTiles))
    }

    @Test("Apple Silicon 24GB, 36GB, and 64GB+ hardware profiles satisfy UMA budgets, valid quants, Compose v2.3 YAML parsing, and JSON round-trip")
    func hardwareProfilesMemoryBoundsAndPresetGeneration() throws {
        let profiles = CutsceneGraphProfiles.all
        #expect(profiles.map { $0.tier } == [.unified24GB, .unified36GB, .unified64GBPlus])
        #expect(CutsceneGraphProfiles.recommended(forHostUMAGiB: 24).id == CutsceneGraphProfiles.profile24GB.id)
        #expect(CutsceneGraphProfiles.recommended(forHostUMAGiB: 36).id == CutsceneGraphProfiles.profile36GB.id)
        #expect(CutsceneGraphProfiles.recommended(forHostUMAGiB: 64).id == CutsceneGraphProfiles.profile64GBPlus.id)
        #expect(CutsceneGraphProfiles.recommended(forHostUMAGiB: 128).id == CutsceneGraphProfiles.profile64GBPlus.id)

        for profile in profiles {
            #expect(profile.fitsHostUMA)
            #expect(profile.effectivePeakGiB <= profile.maxSafeWorkingSetGiB)
            #expect(profile.effectivePeakGiB <= Double(profile.hostUMAGiB) * 0.85)
            for quant in profile.models.quantSpecs {
                _ = try QuantizationTarget.parse(quant)
            }
            let config = try profile.buildPipelineConfig(sceneID: "scene_\(profile.hostUMAGiB)gb")
            let plan = try CutsceneGraphExecutionPlanner.compile(config, memoryProfile: profile.memoryProfile)
            #expect(plan.isTopologicallyOrdered() && plan.timeline.segments.count == 17)

            let yaml = profile.renderYAML(sceneID: "scene_\(profile.hostUMAGiB)gb")
            let parsed = try ComposeFile.parse(yaml, file: "\(profile.id).yaml")
            #expect(parsed.version == 2 && parsed.schemaMinorVersion == 3)
            #expect(parsed.issues.isEmpty)
            #expect(parsed.cutsceneGraph?.master.size == "1344x768")
            #expect(parsed.cutsceneGraph?.segments.size == "1280x720")

            let json = try profile.renderJSON(sceneID: "scene_\(profile.hostUMAGiB)gb")
            let decoded = try JSONDecoder().decode(CutscenePipelineConfig.self, from: json)
            #expect(decoded == config)
        }
    }
}

extension W56CutsceneGraphComposeTests {
    private static func buildWaterTestFrames(
        shape: CutsceneFrameShape,
        waterStep: Float,
        skyStep: Float
    ) -> [Float] {
        let halfY = shape.height / 2
        var data = [Float](repeating: 0.0, count: shape.frames * shape.height * shape.width * shape.channels)
        for t in 0 ..< shape.frames {
            for y in 0 ..< shape.height {
                let delta = y >= halfY ? waterStep : skyStep
                for x in 0 ..< shape.width {
                    let base = 0.20 + Float(x) * 0.01 + Float(y) * 0.005
                    let value = min(0.95, max(0.05, base + Float(t) * delta))
                    let offset = ((t * shape.height + y) * shape.width + x) * shape.channels
                    for ch in 0 ..< shape.channels {
                        data[offset + ch] = min(0.98, value + Float(ch) * 0.01)
                    }
                }
            }
        }
        return data
    }

    @Test("ocean_MAE MLX computation matches CPU reference within 1e-6, isolates water ROI, and enforces deterministic retry and exhaustion policy")
    func oceanMAEMLXParityAndRetryPolicy() throws {
        let shape = CutsceneFrameShape(frames: 5, height: 12, width: 16, channels: 3)
        let waterROI = CutsceneNormalizedRect(x: 0.0, y: 0.5, width: 1.0, height: 0.5)
        let gateConfig = OceanMAEGateConfig(minMAE: 0.012, maxMAE: 0.18, waterROI: waterROI, maxRetries: 3, seedIncrement: 1_009)
        let evaluator = try OceanMAEGateEvaluator(config: gateConfig)

        let healthyBuffer = Self.buildWaterTestFrames(shape: shape, waterStep: 0.065, skyStep: 0.001)
        let healthyMLX = MLXArray(healthyBuffer, [shape.frames, shape.height, shape.width, shape.channels])
        let cpuHealthy = try OceanMAEGateEvaluator.computeWaterROIMAE(frames: healthyBuffer, shape: shape, roi: waterROI)
        let mlxHealthy = try CutsceneGraphExecutionPlanner.computeOceanMAEMLX(frames: healthyMLX, roi: waterROI)
        #expect(abs(cpuHealthy - 0.065) < 1e-6)
        #expect(abs(mlxHealthy - cpuHealthy) < 1e-6)

        let acceptCPU = try evaluator.evaluate(frames: healthyBuffer, shape: shape, baseSeed: 42, attempt: 0)
        let acceptMLX = try CutsceneGraphExecutionPlanner.evaluateOceanMAEMLX(frames: healthyMLX, config: gateConfig, baseSeed: 42, attempt: 0)
        guard case .accept(let maeCPU, let aCPU, let sCPU) = acceptCPU,
              case .accept(let maeMLX, let aMLX, let sMLX) = acceptMLX else {
            Issue.record("Expected healthy accept from both CPU and MLX")
            return
        }
        #expect(aCPU == 0 && aMLX == 0 && sCPU == 42 && sMLX == 42 && abs(maeCPU - maeMLX) < 1e-6)

        let frozenWaterBuffer = Self.buildWaterTestFrames(shape: shape, waterStep: 0.0, skyStep: 0.12)
        let frozenWaterMLX = MLXArray(frozenWaterBuffer, [shape.frames, shape.height, shape.width, shape.channels])
        let cpuFrozen = try OceanMAEGateEvaluator.computeWaterROIMAE(frames: frozenWaterBuffer, shape: shape, roi: waterROI)
        let mlxFrozen = try CutsceneGraphExecutionPlanner.computeOceanMAEMLX(frames: frozenWaterMLX, roi: waterROI)
        #expect(cpuFrozen < 1e-12 && mlxFrozen < 1e-6)

        let retry0 = try CutsceneGraphExecutionPlanner.evaluateOceanMAEMLX(frames: frozenWaterMLX, config: gateConfig, baseSeed: 500, attempt: 0)
        guard case .retry(_, let kind0, let nextAttempt0, let nextSeed0) = retry0 else {
            Issue.record("Expected static water retry at attempt 0")
            return
        }
        #expect(kind0 == .tooStatic && nextAttempt0 == 1 && nextSeed0 == 1_509)

        let exhausted = try CutsceneGraphExecutionPlanner.evaluateOceanMAEMLX(frames: frozenWaterMLX, config: gateConfig, baseSeed: 500, attempt: 3)
        guard case .rejectExhausted(_, let kindEnd, let attemptsUsed, let lastSeed) = exhausted else {
            Issue.record("Expected rejectExhausted at maxRetries")
            return
        }
        #expect(kindEnd == .tooStatic && attemptsUsed == 4 && lastSeed == 3_527)

        let chaoticDecision = try evaluator.evaluate(mae: 0.25, baseSeed: 500, attempt: 1)
        guard case .retry(_, let chaoticKind, let nextAttempt1, let nextSeed1) = chaoticDecision else {
            Issue.record("Expected chaotic water retry")
            return
        }
        #expect(chaoticKind == .tooChaotic && nextAttempt1 == 2 && nextSeed1 == 2_518)
    }

    @Test("End-to-end synthetic 5-stage pipeline executes all 17 segments with ocean_MAE retry recovery and emits verified scene.json")
    func endToEndSyntheticPipelineAndSceneJSONRoundTrip() throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("w56-cutscene-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let config = try CutsceneGraphProfiles.profile36GB.buildPipelineConfig(sceneID: "w56_sail_cutscene")
        let options = CutsceneSyntheticExecutionOptions(
            syntheticDimensions: VideoDimensions(width: 16, height: 16),
            syntheticRawFrames: 5,
            forcedStaticAttemptsBySegmentID: ["sunny_loop": 1, "storm_i2v_xfade": 2],
            outputDirectoryURL: tempDir,
            memoryProfile: CutsceneGraphProfiles.profile36GB.memoryProfile
        )
        let report = try CutsceneGraphExecutionPlanner.executeSyntheticPipeline(config, options: options)
        #expect(report.stageRecords.map { $0.stage } == CutscenePipelineStage.allCases)
        #expect(report.stageRecords[3].totalRetries == 3)
        #expect(report.segmentResults.count == 17)
        #expect(report.manifest.hasCompleteFourWeatherGraph)
        #expect(report.manifest.totalFrames == 17 * 8)

        let sunnyResult = try #require(report.segmentResults.first { $0.segmentID == "sunny_loop" })
        let stormXfadeResult = try #require(report.segmentResults.first { $0.segmentID == CutsceneSegmentSpec.stormCrossfadeSegmentID })
        #expect(sunnyResult.retriesUsed == 1 && stormXfadeResult.retriesUsed == 2)
        #expect(report.manifest.verificationDigests.count == 17)
        #expect(report.manifest.segmentDurationsSeconds.count == 17)

        let writtenURL = try #require(report.sceneJSONURL)
        let diskBytes = try Data(contentsOf: writtenURL)
        #expect(diskBytes == report.sceneJSON)
        let roundTripped = try CutsceneSceneGraphDocument.decodeAndValidate(
            from: diskBytes,
            requiredExtraSegmentIDs: [CutsceneSegmentSpec.stormCrossfadeSegmentID]
        )
        #expect(roundTripped == report.document)
        #expect(roundTripped.nodes == CutsceneWeatherState.allCases)
        #expect(roundTripped.codecProfile.codec == "h264_videotoolbox_high" && roundTripped.codecProfile.bFrames == 0)

        let tamperedString = String(decoding: diskBytes, as: UTF8.self).replacingOccurrences(
            of: roundTripped.manifestSHA256,
            with: String(repeating: "0", count: 64)
        )
        #expect(throws: BasaltError.self) {
            _ = try CutsceneSceneGraphDocument.decodeAndValidate(from: Data(tamperedString.utf8))
        }

        let exhaustedOptions = CutsceneSyntheticExecutionOptions(
            syntheticDimensions: VideoDimensions(width: 16, height: 16),
            syntheticRawFrames: 5,
            forcedStaticAttemptsBySegmentID: ["sunny_loop": 10],
            memoryProfile: CutsceneGraphProfiles.profile36GB.memoryProfile
        )
        #expect(throws: BasaltError.self) {
            _ = try CutsceneGraphExecutionPlanner.executeSyntheticPipeline(config, options: exhaustedOptions)
        }
    }
}

extension W56CutsceneGraphComposeTests {
    @Test("Fail-closed validation rejects invalid denoise, tile geometry, frame counts, weather graph connectivity, ocean_MAE bounds, and unsafe paths")
    func failClosedInvalidConfigRejections() throws {
        let base = try CutscenePipelineConfig().validated()
        let mutations: [(String, (inout CutscenePipelineConfig) -> Void)] = [
            ("denoise_zero", { $0.stage2.denoise = 0.0 }),
            ("denoise_above_one", { $0.stage2.denoise = 1.05 }),
            ("denoise_nan", { $0.stage2.denoise = .nan }),
            ("invalid_tile_rows", { $0.stage5.tiles.tileRows = 0 }),
            ("invalid_tile_overlap", { $0.stage5.tiles.inputOverlapPixels = 900 }),
            ("invalid_upscale_factor", { $0.stage5.tiles.upscaleFactor = 3 }),
            ("non_positive_frames", { $0.stage4.format.frames = 0 }),
            ("non_4k_plus_1_frames", { $0.stage4.format.frames = 80 }),
            ("missing_transition", { $0.stage4.segments.removeAll { $0.id == "sunny_to_night" } }),
            ("missing_self_loop", { $0.stage4.segments.removeAll { $0.id == "golden_loop" } }),
            ("duplicate_segment_id", { $0.stage4.segments.append($0.stage4.segments[0]) }),
            ("inverted_mae_band", { $0.stage4.oceanMAEGate.minMAE = 0.25; $0.stage4.oceanMAEGate.maxMAE = 0.10 }),
            ("zero_seed_increment", { $0.stage4.oceanMAEGate.seedIncrement = 0 }),
            ("measure_after_grain", { $0.stage4.oceanMAEGate.measureBeforeGrain = false }),
            ("nonzero_b_frames", { $0.stage5.postAndCodec.bFrames = 2 }),
            ("traversal_output_dir", { $0.outputDirectory = "../escape" }),
            ("unsafe_manifest_name", { $0.stage5.manifestFileName = "scene.txt" }),
        ]

        for (label, mutate) in mutations {
            var bad = base
            mutate(&bad)
            #expect(throws: BasaltError.self, "Expected validation failure for \(label)") {
                _ = try bad.validated()
            }
        }

        var nanClip = [Float](repeating: 0.4, count: 2 * 4 * 4 * 3)
        nanClip[5] = .nan
        let tinyShape = CutsceneFrameShape(frames: 2, height: 4, width: 4, channels: 3)
        #expect(throws: BasaltError.self) {
            _ = try OceanMAEGateEvaluator.computeWaterROIMAE(frames: nanClip, shape: tinyShape, roi: .fullFrame)
        }
        let nanMLX = MLXArray(nanClip, [2, 4, 4, 3])
        #expect(throws: BasaltError.self) {
            _ = try CutsceneGraphExecutionPlanner.computeOceanMAEMLX(frames: nanMLX, roi: .fullFrame)
        }

        let tiny8GBProfile = CutsceneMemoryProfile(
            id: "tiny_8gb",
            hostUMAGiB: 8,
            strictPhasedTeardown: true,
            stagePeakGiB: ["stage4_video_dit": 15.8],
            transitionHeadroomGiB: 1.5
        )
        #expect(throws: BasaltError.self) {
            _ = try CutsceneGraphExecutionPlanner.compile(base, memoryProfile: tiny8GBProfile)
        }
    }
}

extension W56CutsceneGraphComposeTests {
    @Test
    func stormOverlapChangesOnlyTheCrossfadeSegment() throws {
        var config = try CutsceneGraphProfiles.profile36GB.buildPipelineConfig(sceneID: "overlap")
        config.stage4.stormCrossfadeFrames = 1
        let single = try CutsceneGraphExecutionPlanner.executeSyntheticPipeline(config)
        config.stage4.stormCrossfadeFrames = 3
        let wider = try CutsceneGraphExecutionPlanner.executeSyntheticPipeline(config)
        let id = CutsceneSegmentSpec.stormCrossfadeSegmentID
        let first = try #require(single.segmentResults.first { $0.segmentID == id })
        let second = try #require(wider.segmentResults.first { $0.segmentID == id })
        #expect(first.emittedFrames == 8 && second.emittedFrames == 8)
        #expect(first.digestSHA256 != second.digestSHA256)
        #expect(single.segmentResults.filter { $0.segmentID != id } == wider.segmentResults.filter { $0.segmentID != id })
        config.stage4.stormCrossfadeFrames = 81
        #expect(throws: BasaltError.self) {
            _ = try config.validated()
        }
    }

    @Test
    func weatherCoverageRequiresEveryTransitionMode() throws {
        let segments = CutsceneSegmentSpec.canonical17Segments()
        var inputs = segments.map { segment in
            let metrics = CutsceneSegmentQualityMetrics(
                nativeMotionMAE: 0.02, seamErrorL1: 0, retryCount: 0, finalSeed: segment.baseSeed,
                segmentSHA256: CutsceneSceneManifestBuilder.sha256Hex(of: Data(segment.id.utf8))
            )
            return CutsceneManifestSegmentInput(
                edgeID: segment.id, from: segment.from.rawValue, to: segment.to.rawValue,
                mode: segment.mode, frameCount: segment.emittedFrameCount, metrics: metrics
            )
        }
        let states = CutsceneWeatherState.allCases.map(\.rawValue)
        let candidates = [0, 3, 4, inputs.count - 1]
        for index in candidates {
            let previous = inputs[index].mode
            inputs[index].mode = previous == .i2vCrossfade ? .flf2vLoop : .i2vCrossfade
            let request = CutsceneSceneManifestBuildRequest(sceneID: "coverage", states: states, segments: inputs)
            let manifest = try CutsceneSceneManifestBuilder.build(request)
            #expect(!manifest.hasCompleteFourWeatherGraph)
            inputs[index].mode = previous
        }
    }
}
