import BasaltCore
import Foundation
import Testing

@Suite("Cutscene graph value core timing, forced IDR alignment, and manifest schema (#1805)")
struct W41CutsceneGraphPlanCoreTests {
    private static func makeValidSpec(
        canvas: CutsceneCanvasSpec = CutsceneCanvasSpec(width: 1_280, height: 720, spatialDivisor: 16, temporalDivisor: 4),
        edges: [CutsceneSegmentEdge]? = nil,
        policy: CutscenePipelinePolicy = CutscenePipelinePolicy()
    ) -> CutsceneGraphSpec {
        let timing = CutsceneSegmentEdge.Timing(
            rawFrameCount: 81,
            interpolationFactor: 2,
            timebase: 30,
            endpointRule: .halfOpenSharedEndpoint
        )
        let defaultEdges = edges ?? [
            CutsceneSegmentEdge(
                id: "idle_loop",
                startState: "idle",
                endState: "idle",
                mode: .flf2vLoop,
                timing: timing,
                baseSeed: 100
            ),
            CutsceneSegmentEdge(
                id: "idle_to_alert",
                startState: "idle",
                endState: "alert",
                mode: .flf2vTransition,
                timing: timing,
                baseSeed: 5_000
            ),
            CutsceneSegmentEdge(
                id: "alert_to_idle",
                startState: "alert",
                endState: "idle",
                mode: .i2vCrossfade,
                timing: timing,
                baseSeed: 9_000
            ),
        ]
        return CutsceneGraphSpec(
            sceneID: "tavern_hearth_01",
            outputDirectory: "/tmp/basalt-cutscenes/tavern_hearth_01",
            canvas: canvas,
            states: ["idle", "alert"],
            edges: defaultEdges,
            policy: policy
        )
    }

    @Test("Half-open shared endpoint emits 81 -> 161 -> [0, 160) ticks and standalone emits [0, 161)")
    func halfOpenAndStandaloneTickArithmetic() {
        let halfOpen = CutsceneSegmentEdge(
            id: "seg_half", startState: "a", endState: "b", mode: .flf2vTransition,
            timing: CutsceneSegmentEdge.Timing(rawFrameCount: 81, interpolationFactor: 2, timebase: 30, endpointRule: .halfOpenSharedEndpoint),
            baseSeed: 7
        )
        #expect(halfOpen.interpolatedSampleCount == 161)
        #expect(halfOpen.emittedFrameCount == 160)
        #expect(halfOpen.tickRange(startingAt: 0) == 0 ..< 160)
        #expect(halfOpen.tickRange(startingAt: 160) == 160 ..< 320)

        let standalone = CutsceneSegmentEdge(
            id: "seg_standalone", startState: "a", endState: "b", mode: .flf2vLoop,
            timing: CutsceneSegmentEdge.Timing(rawFrameCount: 81, interpolationFactor: 2, timebase: 30, endpointRule: .inclusiveStandalone),
            baseSeed: 7
        )
        #expect(standalone.interpolatedSampleCount == 161)
        #expect(standalone.emittedFrameCount == 161)
        #expect(standalone.tickRange(startingAt: 0) == 0 ..< 161)

        let native1x = CutsceneSegmentEdge(
            id: "seg_1x", startState: "a", endState: "b",
            timing: CutsceneSegmentEdge.Timing(rawFrameCount: 81, interpolationFactor: 1, timebase: 30, endpointRule: .halfOpenSharedEndpoint)
        )
        #expect(native1x.interpolatedSampleCount == 81 && native1x.emittedFrameCount == 80)

        let interp4x = CutsceneSegmentEdge(
            id: "seg_4x", startState: "a", endState: "b",
            timing: CutsceneSegmentEdge.Timing(rawFrameCount: 81, interpolationFactor: 4, timebase: 60, endpointRule: .halfOpenSharedEndpoint)
        )
        #expect(interp4x.interpolatedSampleCount == 321 && interp4x.emittedFrameCount == 320)
    }

    @Test("Multi-segment timeline packs contiguous [0, 160), [160, 320), [320, 480) ranges and forces boundary IDR when gopSize 15 does not divide 160")
    func multiSegmentContiguousTimelineAndForcedBoundaryIDR() throws {
        let spec = Self.makeValidSpec()
        let plan = try CutsceneGraphValidator.planTimeline(spec)

        #expect(plan.sceneID == "tavern_hearth_01")
        #expect(plan.timebase == 30)
        #expect(plan.totalFrames == 480)
        #expect(plan.segments.count == 3)
        #expect(plan.segments[0].tickRange == 0 ..< 160)
        #expect(plan.segments[1].tickRange == 160 ..< 320)
        #expect(plan.segments[2].tickRange == 320 ..< 480)
        #expect(plan.forcedBoundaryIDRFrames == [0, 160, 320])
        #expect(!160.isMultiple(of: spec.mastering.gopSize))
        #expect(!320.isMultiple(of: spec.mastering.gopSize))
        #expect(plan.segments[0].idrFrames == [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150])
        #expect(plan.segments[1].idrFrames == [160, 175, 190, 205, 220, 235, 250, 265, 280, 295, 310])
        #expect(plan.segments[2].idrFrames == [320, 335, 350, 365, 380, 395, 410, 425, 440, 455, 470])
        #expect(plan.allIDRFrames.contains(0) && plan.allIDRFrames.contains(160) && plan.allIDRFrames.contains(320))
        #expect(!plan.allIDRFrames.contains(165))
        #expect(plan.segments[0].seedSchedule == [100, 1_109, 2_118, 3_127])
        #expect(plan.segments[1].seedSchedule == [5_000, 6_009, 7_018, 8_027])
        #expect(plan.tileDimensions == VideoDimensions(width: 1_408, height: 848))
    }

    @Test("SceneManifest JSON Codable round-trip preserves exact ticks, IDR frames, quality provenance, and snake_case keys")
    func sceneManifestCodableRoundTrip() throws {
        let spec = Self.makeValidSpec()
        let plan = try CutsceneGraphValidator.planTimeline(spec)
        let firstEdge = try #require(spec.edges.first)
        let firstSegment = try #require(plan.segments.first)

        let provenance = CutsceneSegmentProvenance(
            edge: firstEdge,
            tickRange: firstSegment.tickRange,
            idrFrames: firstSegment.idrFrames,
            metrics: CutsceneSegmentQualityMetrics(
                nativeMotionMAE: 0.042,
                seamErrorL1: 0.0031,
                retryCount: 1,
                finalSeed: firstSegment.seedSchedule[1],
                segmentSHA256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            )
        )
        let manifest = SceneManifest(
            sceneID: plan.sceneID,
            timebase: plan.timebase,
            totalFrames: plan.totalFrames,
            edges: [provenance]
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let encoded = try encoder.encode(manifest)
        let rootObj = try #require(try JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        #expect(rootObj["scene_id"] as? String == "tavern_hearth_01")
        #expect(rootObj["manifest_version"] as? Int == 1)
        #expect(rootObj["total_frames"] as? Int == 480)
        let rawEdges = try #require(rootObj["edges"] as? [[String: Any]])
        let firstRaw = try #require(rawEdges.first)
        #expect(firstRaw["start_tick"] as? Int == 0)
        #expect(firstRaw["end_tick"] as? Int == 160)
        #expect(firstRaw["native_motion_mae"] != nil)
        #expect(firstRaw["seam_error_l1"] != nil)
        #expect(firstRaw["segment_sha256"] != nil)

        let decoded = try JSONDecoder().decode(SceneManifest.self, from: encoded)
        #expect(decoded == manifest)
        #expect(decoded.edges[0].frameCount == 160)

        let specRoundTrip = try JSONDecoder().decode(CutsceneGraphSpec.self, from: try encoder.encode(spec))
        #expect(specRoundTrip == spec)

        let minimalProfileJSON = Data(
            #"{"id":"p64","hostUMAGiB":64,"strictPhasedTeardown":true,"stagePeakGiB":{"dit":40.0}}"#.utf8
        )
        let decodedProfile = try JSONDecoder().decode(CutsceneMemoryProfile.self, from: minimalProfileJSON)
        #expect(decodedProfile.transitionHeadroomGiB == 0.0)
        #expect(decodedProfile.effectivePeakGiB == 40.0)
    }
}

extension W41CutsceneGraphPlanCoreTests {
    private static func makeBaseSpec() -> CutsceneGraphSpec {
        let timing = CutsceneSegmentEdge.Timing(
            rawFrameCount: 81,
            interpolationFactor: 2,
            timebase: 30,
            endpointRule: .halfOpenSharedEndpoint
        )
        return CutsceneGraphSpec(
            sceneID: "castle_gate",
            outputDirectory: "/tmp/cutscenes/castle_gate",
            canvas: CutsceneCanvasSpec(width: 1_280, height: 720, spatialDivisor: 16, temporalDivisor: 4),
            states: ["closed", "open"],
            edges: [
                CutsceneSegmentEdge(
                    id: "open_gate",
                    startState: "closed",
                    endState: "open",
                    mode: .flf2vTransition,
                    timing: timing,
                    baseSeed: 42
                ),
            ],
            policy: CutscenePipelinePolicy()
        )
    }

    @Test("Spatial divisor accepts 1280x720 for divisor 16 and rejects 720 for divisor 32")
    func spatialAndTemporalDivisorBoundaries() throws {
        var spec16 = Self.makeBaseSpec()
        spec16.spatialDivisor = 16
        try CutsceneGraphValidator.validate(spec16)

        var spec32 = spec16
        spec32.spatialDivisor = 32
        #expect(throws: BasaltError.self) {
            try CutsceneGraphValidator.validate(spec32)
        }

        var valid32 = spec32
        valid32.height = 736
        try CutsceneGraphValidator.validate(valid32)

        var badTemporal = spec16
        badTemporal.edges[0].rawFrameCount = 80
        #expect(throws: BasaltError.self) {
            try CutsceneGraphValidator.validate(badTemporal)
        }

        var temporal1 = badTemporal
        temporal1.temporalDivisor = 1
        try CutsceneGraphValidator.validate(temporal1)
    }

    @Test("Memory envelope rejects 78 GiB peak on 64 GiB UMA host, transition headroom overflow, and non-phased resident overshoot")
    func memoryEnvelopeRejectionOn64GBUMA() {
        var peak78 = Self.makeBaseSpec()
        peak78.memoryProfile = CutsceneMemoryProfile(
            id: "too_large",
            hostUMAGiB: 64,
            strictPhasedTeardown: true,
            stagePeakGiB: ["video_dit": 78.0],
            transitionHeadroomGiB: 0.0
        )
        do {
            try CutsceneGraphValidator.validate(peak78)
            Issue.record("Expected outOfMemory error for 78 GiB peak on 64 GiB host")
        } catch {
            guard case .outOfMemory(let requestedMB, let availableMB) = error else {
                Issue.record("Expected .outOfMemory, got \(error)")
                return
            }
            #expect(requestedMB == 79_872)
            #expect(availableMB == 55_705)
        }

        var headroomOverflow = Self.makeBaseSpec()
        headroomOverflow.memoryProfile = CutsceneMemoryProfile(
            id: "headroom_overflow",
            hostUMAGiB: 64,
            strictPhasedTeardown: true,
            stagePeakGiB: ["video_dit": 52.0],
            transitionHeadroomGiB: 3.0
        )
        #expect(throws: BasaltError.self) {
            try CutsceneGraphValidator.validate(headroomOverflow)
        }

        var residentOvershoot = Self.makeBaseSpec()
        residentOvershoot.memoryProfile.strictPhasedTeardown = false
        #expect(throws: BasaltError.self) {
            try CutsceneGraphValidator.validate(residentOvershoot)
        }

        var nanPeak = Self.makeBaseSpec()
        nanPeak.memoryProfile.stagePeakGiB["video_dit"] = .nan
        #expect(throws: BasaltError.self) {
            try CutsceneGraphValidator.validate(nanPeak)
        }
    }

    @Test("Motion gate rejects NaN, negative, inverted MAE bounds, measureBeforeGrain false, invalid retries, and zero stride")
    func motionGateValidationRejections() {
        let invalidPolicies: [CutsceneMotionGatePolicy] = [
            CutsceneMotionGatePolicy(minMAE: .nan, maxMAE: 0.2),
            CutsceneMotionGatePolicy(minMAE: 0.01, maxMAE: .infinity),
            CutsceneMotionGatePolicy(minMAE: -0.01, maxMAE: 0.2),
            CutsceneMotionGatePolicy(minMAE: 0.2, maxMAE: 0.2),
            CutsceneMotionGatePolicy(minMAE: 0.25, maxMAE: 0.2),
            CutsceneMotionGatePolicy(minMAE: 0.01, maxMAE: 0.2, measureBeforeGrain: false),
            CutsceneMotionGatePolicy(minMAE: 0.01, maxMAE: 0.2, maxRetries: -1),
            CutsceneMotionGatePolicy(minMAE: 0.01, maxMAE: 0.2, maxRetries: 17),
            CutsceneMotionGatePolicy(minMAE: 0.01, maxMAE: 0.2, seedStride: 0),
        ]
        for policy in invalidPolicies {
            var spec = Self.makeBaseSpec()
            spec.motionGate = policy
            #expect(throws: BasaltError.self) {
                try CutsceneGraphValidator.validate(spec)
            }
        }

        var overflowSeed = Self.makeBaseSpec()
        overflowSeed.edges[0].baseSeed = UInt64.max
        #expect(throws: BasaltError.self) {
            try CutsceneGraphValidator.validate(overflowSeed)
        }
    }
}

extension W41CutsceneGraphPlanCoreTests {
    @Test(
        "Motion gate rejects out-of-bounds, zero-area, and non-finite ROI rectangles",
        arguments: [
            CutsceneNormalizedRect(x: -0.05, y: 0.0, width: 0.5, height: 0.5),
            CutsceneNormalizedRect(x: 0.0, y: -0.1, width: 0.5, height: 0.5),
            CutsceneNormalizedRect(x: 0.1, y: 0.1, width: 0.0, height: 0.5),
            CutsceneNormalizedRect(x: 0.1, y: 0.1, width: 0.5, height: -0.2),
            CutsceneNormalizedRect(x: 0.6, y: 0.0, width: 0.5, height: 0.5),
            CutsceneNormalizedRect(x: 0.0, y: 0.7, width: 0.5, height: 0.4),
            CutsceneNormalizedRect(x: 1.0, y: 0.0, width: 1e-300, height: 0.5),
            CutsceneNormalizedRect(x: .nan, y: 0.0, width: 0.5, height: 0.5),
        ]
    )
    func roiOutOfBoundsRejection(_ badROI: CutsceneNormalizedRect) {
        var spec = Self.makeBaseSpec()
        spec.motionGate.roi = badROI
        #expect(!badROI.isValid)
        #expect(throws: BasaltError.self) {
            try CutsceneGraphValidator.validate(spec)
        }
    }

    @Test("Mastering rejects nonzero bFrames, invalid GOP/codec/upscale/grid, negative denoise/grain, and tile integer overflow")
    func masteringValidationRejections() {
        var badBFrames = Self.makeBaseSpec()
        badBFrames.mastering.bFrames = 2
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(badBFrames) }

        var badGOP = Self.makeBaseSpec()
        badGOP.mastering.gopSize = 0
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(badGOP) }

        var badCodec = Self.makeBaseSpec()
        badCodec.mastering.codec = "vp9_software"
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(badCodec) }

        var badUpscale = Self.makeBaseSpec()
        badUpscale.mastering.upscaleFactor = 3
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(badUpscale) }

        var badGrid = Self.makeBaseSpec()
        badGrid.mastering.tileGridRows = 9
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(badGrid) }

        var badOverlap = Self.makeBaseSpec()
        badOverlap.mastering.overlapPixels = -1
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(badOverlap) }

        var overflowOverlap = Self.makeBaseSpec()
        overflowOverlap.mastering.overlapPixels = Int.max / 2 + 1
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(overflowOverlap) }

        var overflowTileArea = Self.makeBaseSpec()
        overflowTileArea.mastering.tileGridRows = 1
        overflowTileArea.mastering.tileGridCols = 1
        overflowTileArea.mastering.outputWidth = 1_000_000_000
        overflowTileArea.mastering.outputHeight = 1_000_000_000
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(overflowTileArea) }

        var badGrain = Self.makeBaseSpec()
        badGrain.mastering.filmGrainStrength = -0.05
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(badGrain) }

        var nanDenoise = Self.makeBaseSpec()
        nanDenoise.mastering.temporalDenoiseStrength = .nan
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(nanDenoise) }
    }

    @Test("Path traversal, NUL bytes, unknown states, duplicate edges, and mixed timebases are rejected")
    func pathTraversalAndGraphTopologyRejections() {
        for badDir in ["../escape", "/tmp/cutscenes/../etc", "/tmp/bad\0dir", "out\\escape", "   "] {
            var spec = Self.makeBaseSpec()
            spec.outputDirectory = badDir
            #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(spec) }
        }
        for badSceneID in ["..", "../scene", "a/b", "scene\0id", ""] {
            var spec = Self.makeBaseSpec()
            spec.sceneID = badSceneID
            #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(spec) }
        }

        var duplicateStates = Self.makeBaseSpec()
        duplicateStates.states = ["idle", "idle"]
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(duplicateStates) }

        var missingState = Self.makeBaseSpec()
        missingState.edges[0].endState = "ghost"
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(missingState) }

        var duplicateEdgeID = Self.makeBaseSpec()
        duplicateEdgeID.edges.append(duplicateEdgeID.edges[0])
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(duplicateEdgeID) }

        var mixedTimebase = Self.makeBaseSpec()
        var second = mixedTimebase.edges[0]
        second.id = "close_gate"
        second.timebase = 24
        mixedTimebase.edges.append(second)
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(mixedTimebase) }
    }
}

extension W41CutsceneGraphPlanCoreTests {
    @Test("Decoded segment bounds cannot trap when inspecting a timeline or manifest")
    func decodedTickBounds() throws {
        let spec = Self.makeBaseSpec()
        let plan = try CutsceneGraphValidator.planTimeline(spec)
        let segment = try #require(plan.segments.first)
        let data = try JSONEncoder().encode(segment)
        var object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let edge = try #require(spec.edges.first)
        var record = CutsceneSegmentProvenance(
            edge: edge, tickRange: segment.tickRange, idrFrames: segment.idrFrames,
            metrics: .init(nativeMotionMAE: 0, seamErrorL1: 0, retryCount: 0, finalSeed: 42, segmentSHA256: "abc")
        )
        let cases = [
            (Int.max, Int.min, 0), (Int.min, Int.max, 0), (-1, 9, 0), (9, 1, 0),
            (0, Int.max, Int.max), (Int.max - 1, Int.max, 1), (160, 320, 160)
        ]
        for (start, end, expected) in cases {
            object["startTick"] = start
            object["endTick"] = end
            let json = try JSONSerialization.data(withJSONObject: object)
            let decoded = try JSONDecoder().decode(CutscenePlannedSegment.self, from: json)
            record.startTick = start
            record.endTick = end
            #expect(decoded.startTick == start && decoded.endTick == end)
            #expect(decoded.tickRange.count == expected)
            #expect(record.frameCount == expected)
        }
    }

    @Test("An invalid timing never allocates IDR frames", arguments: [1, 261, Int.max - 2, Int.max])
    func oversizedKeyframeList(frames: Int) throws {
        var spec = Self.makeBaseSpec()
        spec.edges[0].rawFrameCount = frames
        spec.edges[0].interpolationFactor = 1
        spec.mastering.gopSize = 1
        #expect(throws: BasaltError.self) {
            try CutsceneGraphValidator.planTimeline(spec)
        }
        #expect(spec.edges[0].alignedKeyframes(gopSize: 1).isEmpty)
    }

    @Test("Maximum video duration accepts 4x interpolation and a keyframe on every tick")
    func maximumKeyframeList() throws {
        var spec = Self.makeBaseSpec()
        spec.edges[0].rawFrameCount = VideoGenerationRequest.maxFrames
        spec.edges[0].interpolationFactor = 4
        spec.edges[0].endpointRule = .inclusiveStandalone
        spec.mastering.gopSize = 1
        let plan = try CutsceneGraphValidator.planTimeline(spec)
        let segment = try #require(plan.segments.first)
        #expect(segment.idrFrames == Array(0 ... 1_024))
        spec.edges[0].interpolationFactor = Int.max
        #expect(spec.edges[0].alignedKeyframes(gopSize: 1).isEmpty)
    }
}
