import BasaltCore
import Foundation
import Testing

@Suite("W48CutsceneMasteringTests")
struct W48CutsceneMasteringTests {
    private static func makeLumaFrames(
        width: Int,
        height: Int,
        frameCount: Int,
        roiDelta: Double,
        outsideDelta: Double = 0.0
    ) -> [[Double]] {
        let halfY = height / 2
        return (0 ..< frameCount).map { frameIdx in
            var buffer = [Double](repeating: 0.2, count: width * height)
            for y in 0 ..< height {
                let delta = y >= halfY ? roiDelta : outsideDelta
                let value = 0.2 + Double(frameIdx) * delta
                for x in 0 ..< width { buffer[y * width + x] = value }
            }
            return buffer
        }
    }

    @Test("Masked ocean_MAE isolates dynamic ROI luminance motion and classifies static, healthy, and chaotic clips in FP64")
    func maskedOceanMAEClassificationAndROIIsolation() throws {
        let oceanRect = CutsceneNormalizedRect(x: 0.0, y: 0.5, width: 1.0, height: 0.5)
        let policy = CutsceneMotionGatePolicy(minMAE: 0.012, maxMAE: 0.18, roi: oceanRect, maxRetries: 3, seedStride: 1_009)
        let mask = try CutsceneMotionLivenessGate.roiMask(width: 8, height: 6, rect: oceanRect)
        #expect(mask.count == 48 && mask.filter { $0 }.count == 24)

        let staticOcean = Self.makeLumaFrames(width: 8, height: 6, frameCount: 5, roiDelta: 0.0, outsideDelta: 0.45)
        let staticMAE = try CutsceneMotionLivenessGate.computeOceanMAE(frames: staticOcean, width: 8, height: 6, mask: mask)
        let staticRectMAE = try CutsceneMotionLivenessGate.computeOceanMAE(frames: staticOcean, width: 8, height: 6, roi: oceanRect)
        #expect(abs(staticMAE - 0.0) < 1e-12 && abs(staticRectMAE - staticMAE) < 1e-12)
        #expect(try CutsceneMotionLivenessGate.classify(oceanMAE: staticMAE, policy: policy) == .tooStatic)

        let healthyOcean = Self.makeLumaFrames(width: 8, height: 6, frameCount: 5, roiDelta: 0.055, outsideDelta: 0.0)
        let healthyMAE = try CutsceneMotionLivenessGate.computeOceanMAE(frames: healthyOcean, width: 8, height: 6, mask: mask)
        #expect(abs(healthyMAE - 0.055) < 1e-12)
        #expect(try CutsceneMotionLivenessGate.classify(oceanMAE: healthyMAE, policy: policy) == .healthy)
        #expect(try CutsceneMotionLivenessGate.classify(oceanMAE: 0.012, policy: policy) == .healthy)
        #expect(try CutsceneMotionLivenessGate.classify(oceanMAE: 0.18, policy: policy) == .healthy)

        let chaoticOcean = Self.makeLumaFrames(width: 8, height: 6, frameCount: 5, roiDelta: 0.28, outsideDelta: 0.0)
        let chaoticMAE = try CutsceneMotionLivenessGate.computeOceanMAE(frames: chaoticOcean, width: 8, height: 6, roi: oceanRect)
        #expect(abs(chaoticMAE - 0.28) < 1e-12)
        #expect(try CutsceneMotionLivenessGate.classify(oceanMAE: chaoticMAE, policy: policy) == .tooChaotic)
    }

    @Test("Deterministic seedStride retry controller schedules baseSeed + attempt * seedStride and tracks best-in-range candidate")
    func deterministicSeedStrideRetriesAndBestInRange() throws {
        let oceanRect = CutsceneNormalizedRect(x: 0.0, y: 0.5, width: 1.0, height: 0.5)
        let policy = CutsceneMotionGatePolicy(minMAE: 0.012, maxMAE: 0.18, roi: oceanRect, maxRetries: 3, seedStride: 1_009)
        var gate = try CutsceneMotionLivenessGate(policy: policy, baseSeed: 100)
        let seed0 = try gate.nextSeed(forAttempt: 0)
        let seed3 = try gate.nextSeed(forAttempt: 3)
        #expect(seed0 == 100 && seed3 == 3_127)
        #expect(throws: BasaltError.self) { _ = try gate.nextSeed(forAttempt: 4) }

        let d0 = try gate.evaluate(frames: Self.makeLumaFrames(width: 4, height: 4, frameCount: 3, roiDelta: 0.002), width: 4, height: 4)
        let d1 = try gate.record(oceanMAE: 0.31)
        let mask = try CutsceneMotionLivenessGate.roiMask(width: 4, height: 4, rect: oceanRect)
        let d2 = try gate.evaluate(frames: Self.makeLumaFrames(width: 4, height: 4, frameCount: 3, roiDelta: 0.095), width: 4, height: 4, mask: mask)
        guard case .retry(let n1, let s1, let a0) = d0,
              case .retry(let n2, let s2, let a1) = d1,
              case .accept(let a2) = d2 else {
            Issue.record("Unexpected retry decisions: \(d0), \(d1), \(d2)")
            return
        }
        #expect(n1 == 1 && s1 == 1_109 && a0.seed == 100 && a0.classification == .tooStatic)
        #expect(n2 == 2 && s2 == 2_118 && a1.seed == 1_109 && a1.classification == .tooChaotic)
        #expect(a2.attempt == 2 && a2.seed == 2_118 && a2.classification == .healthy)
        let finalizedGate = try gate.finalize()
        #expect(finalizedGate == a2 && gate.attemptsUsed == 3 && gate.remainingRetries == 1)

        var bestTracker = try CutsceneMotionLivenessGate(policy: policy, baseSeed: 500)
        _ = try bestTracker.record(oceanMAE: 0.020)
        _ = try bestTracker.record(oceanMAE: 0.094)
        _ = try bestTracker.record(oceanMAE: 0.175)
        let finalPick = try bestTracker.record(oceanMAE: 0.40)
        guard case .accept(let best) = finalPick else {
            Issue.record("Expected best-in-range accept, got \(finalPick)")
            return
        }
        #expect(best.attempt == 1 && best.seed == 1_509 && abs(best.oceanMAE - 0.094) < 1e-12)
        #expect(try bestTracker.finalize() == best)
        let encoded = try JSONEncoder().encode(bestTracker)
        let roundTrip = try JSONDecoder().decode(CutsceneMotionLivenessGate.self, from: encoded)
        #expect(roundTrip == bestTracker)
    }

    @Test("Retry controller caps strictly at maxRetries and fails closed on exhaustion, NaN, infinity, empty mask, and invalid policies")
    func retryExhaustionAndFailClosedRejections() throws {
        let policy = CutsceneMotionGatePolicy(minMAE: 0.012, maxMAE: 0.18, maxRetries: 3, seedStride: 1_009)
        var exhausted = try CutsceneMotionLivenessGate(policy: policy, baseSeed: 7)
        for attempt in 0 ..< 3 {
            let decision = try exhausted.record(oceanMAE: 0.001)
            guard case .retry(let nextAttempt, let nextSeed, _) = decision else {
                Issue.record("Expected retry at attempt \(attempt)")
                return
            }
            #expect(nextAttempt == attempt + 1 && nextSeed == 7 + UInt64(attempt + 1) * 1_009)
        }
        let terminal = try exhausted.record(oceanMAE: 0.35)
        guard case .rejectExhausted(let last) = terminal else {
            Issue.record("Expected rejectExhausted at maxRetries cap")
            return
        }
        #expect(last.attempt == 3 && last.seed == 3_034 && exhausted.remainingRetries == 0)
        #expect(throws: BasaltError.self) { _ = try exhausted.finalize() }
        #expect(throws: BasaltError.self) { _ = try exhausted.record(oceanMAE: 0.05) }

        var gate = try CutsceneMotionLivenessGate(policy: policy, baseSeed: 42)
        for badMAE in [Double.nan, Double.infinity, -Double.infinity, -0.001] {
            #expect(throws: BasaltError.self) { _ = try CutsceneMotionLivenessGate.classify(oceanMAE: badMAE, policy: policy) }
            #expect(throws: BasaltError.self) { _ = try gate.record(oceanMAE: badMAE) }
        }
        var nanInROI = Self.makeLumaFrames(width: 4, height: 4, frameCount: 3, roiDelta: 0.05)
        nanInROI[1][12] = .nan
        #expect(throws: BasaltError.self) { _ = try gate.evaluate(frames: nanInROI, width: 4, height: 4) }

        var nanOutsideROI = Self.makeLumaFrames(width: 4, height: 4, frameCount: 3, roiDelta: 0.05)
        nanOutsideROI[1][0] = .nan
        let bottomMask = try CutsceneMotionLivenessGate.roiMask(width: 4, height: 4, rect: CutsceneNormalizedRect(x: 0.0, y: 0.5, width: 1.0, height: 0.5))
        #expect(throws: BasaltError.self) { _ = try gate.evaluate(frames: nanOutsideROI, width: 4, height: 4, mask: bottomMask) }

        let validFrames = Self.makeLumaFrames(width: 4, height: 4, frameCount: 3, roiDelta: 0.05)
        #expect(throws: BasaltError.self) { _ = try CutsceneMotionLivenessGate.computeOceanMAE(frames: validFrames, width: 4, height: 4, mask: [Bool](repeating: false, count: 16)) }
        #expect(throws: BasaltError.self) { _ = try CutsceneMotionLivenessGate.computeOceanMAE(frames: validFrames, width: 4, height: 4, mask: [true, true]) }
        #expect(throws: BasaltError.self) { _ = try CutsceneMotionLivenessGate.computeOceanMAE(frames: [validFrames[0]], width: 4, height: 4, mask: bottomMask) }
        #expect(throws: BasaltError.self) { _ = try CutsceneMotionLivenessGate.roiMask(width: 10_000, height: 10_000, rect: .fullFrame) }
        #expect(throws: BasaltError.self) { _ = try CutsceneMotionLivenessGate(policy: policy, baseSeed: UInt64.max) }
        for bad in [
            CutsceneMotionGatePolicy(minMAE: .nan, maxMAE: 0.2),
            CutsceneMotionGatePolicy(minMAE: 0.2, maxMAE: 0.1),
            CutsceneMotionGatePolicy(minMAE: 0.01, maxMAE: 0.2, maxRetries: 17),
            CutsceneMotionGatePolicy(minMAE: 0.01, maxMAE: 0.2, seedStride: 0),
            CutsceneMotionGatePolicy(minMAE: 0.01, maxMAE: 0.2, measureBeforeGrain: false),
        ] {
            #expect(throws: BasaltError.self) { _ = try CutsceneMotionLivenessGate(policy: bad, baseSeed: 1) }
        }
    }
}

extension W48CutsceneMasteringTests {
    @Test("4x-UltraSharp 2x2 tile planner maps 1280x720 to 5120x2880 (5K) and 1920x1080 (1080p) with seam margins and zero uncovered pixels")
    func ultraSharp4x2x2TileCoverageAndDownsampleRatios() throws {
        let plan = try CutsceneMasteringTilePlanner.plan(.ultraSharp4x1080p)
        #expect(plan.sourceDimensions == VideoDimensions(width: 1_280, height: 720))
        #expect(plan.upscaledDimensions == VideoDimensions(width: 5_120, height: 2_880))
        #expect(plan.targetDimensions == VideoDimensions(width: 1_920, height: 1_080))
        #expect(plan.upscaleFactor == 4 && plan.tileRows == 2 && plan.tileCols == 2 && plan.tiles.count == 4)
        #expect(abs(plan.downsampleRatioX - (8.0 / 3.0)) < 1e-12 && abs(plan.downsampleRatioY - (8.0 / 3.0)) < 1e-12)
        #expect(plan.estimatedFrameWorkingBytes == Int64(5_120 * 2_880 * 16))
        #expect(plan.estimatedFrameWorkingBytes <= CutsceneMasteringTilePlanner.maxWorkingBufferBytes)
        #expect(CutsceneMasteringTilePlanner.verifyFullCoverage(plan))

        #expect(plan.tiles[0].sourceRect == CutscenePixelRect(x: 0, y: 0, width: 648, height: 368))
        #expect(plan.tiles[1].sourceRect == CutscenePixelRect(x: 632, y: 0, width: 648, height: 368))
        #expect(plan.tiles[2].sourceRect == CutscenePixelRect(x: 0, y: 352, width: 648, height: 368))
        #expect(plan.tiles[3].sourceRect == CutscenePixelRect(x: 632, y: 352, width: 648, height: 368))
        #expect(plan.tiles[0].upscaledRect == CutscenePixelRect(x: 0, y: 0, width: 2_592, height: 1_472))
        #expect(plan.tiles[3].upscaledRect == CutscenePixelRect(x: 2_528, y: 1_408, width: 2_592, height: 1_472))
        #expect(plan.tiles[0].seamBlendMargins == CutsceneTileMargins(left: 0, right: 64, top: 0, bottom: 64))
        #expect(plan.tiles[1].seamBlendMargins == CutsceneTileMargins(left: 64, right: 0, top: 0, bottom: 64))
        #expect(plan.tiles[2].seamBlendMargins == CutsceneTileMargins(left: 0, right: 64, top: 64, bottom: 0))
        #expect(plan.tiles[3].seamBlendMargins == CutsceneTileMargins(left: 64, right: 0, top: 64, bottom: 0))

        var inputHits = [Int](repeating: 0, count: 1_280 * 720)
        for tile in plan.tiles {
            let r = tile.sourceRect
            for y in r.y ..< r.maxY {
                let row = y * 1_280
                for x in r.x ..< r.maxX { inputHits[row + x] += 1 }
            }
        }
        #expect(inputHits.allSatisfy { $0 >= 1 } && inputHits[360 * 1_280 + 640] == 4)
        #expect(inputHits[0] == 1 && inputHits[719 * 1_280 + 1_279] == 1)

        let grid3x3 = CutsceneMasteringTileConfig.TileLayout(rows: 3, cols: 3, inputOverlapPixels: 4)
        let small3x3 = try CutsceneMasteringTilePlanner.plan(
            CutsceneMasteringTileConfig(
                source: VideoDimensions(width: 64, height: 36),
                upscaleFactor: 4,
                target: VideoDimensions(width: 96, height: 54),
                tileLayout: grid3x3
            )
        )
        #expect(CutsceneMasteringTilePlanner.verifyFullCoverage(small3x3) && small3x3.tiles.count == 9)
        let encoded = try JSONEncoder().encode(plan)
        let roundTrip = try JSONDecoder().decode(CutsceneMasteringTilePlan.self, from: encoded)
        #expect(roundTrip == plan)
    }

    @Test("Mastering planner enforces H.264 High -bf 0 -g 15, area downsample filter, and DJ-19 ffmpeg -nostdin flag")
    func ffmpegNostdinAndClosedIDRArgumentsEnforcement() throws {
        let plan = try CutsceneMasteringTilePlanner.plan(.ultraSharp4x1080p)
        let encodeArgs = try CutsceneMasteringTilePlanner.ffmpegEncodeArguments(
            for: plan, inputPath: "scenes/raw_5k.mkv", outputPath: "scenes/seg_000.mp4"
        )
        #expect(encodeArgs.first == "-nostdin")
        #expect(encodeArgs.contains("scale=1920:1080:flags=area"))
        #expect(encodeArgs.contains("libx264") && encodeArgs.contains("high"))
        if let bfIdx = encodeArgs.firstIndex(of: "-bf"), let gIdx = encodeArgs.firstIndex(of: "-g") {
            #expect(encodeArgs[bfIdx + 1] == "0" && encodeArgs[gIdx + 1] == "15")
        } else {
            Issue.record("Missing -bf or -g flag in encodeArgs: \(encodeArgs)")
        }

        let concatArgs = try CutsceneMasteringTilePlanner.losslessConcatFFmpegArguments(
            concatListPath: "scenes/concat.txt", outputPath: "scenes/scene.mp4"
        )
        #expect(concatArgs.first == "-nostdin")
        #expect(concatArgs.contains("concat") && concatArgs.contains("copy") && concatArgs.contains("+faststart"))

        let hevcPolicy = CutsceneMasteringTileConfig.CodecPolicy(codec: .hevcMain, fps: 30, frameCount: 160, gopSize: 15, bFrames: 0)
        let hevcPlan = try CutsceneMasteringTilePlanner.plan(CutsceneMasteringTileConfig(codecPolicy: hevcPolicy))
        #expect(hevcPlan.ffmpegCodecArguments.first == "-nostdin" && hevcPlan.ffmpegCodecArguments.contains("libx265"))

        let invalidArgLists: [[String]] = [
            ["-y", "-i", "in.mp4", "-c:v", "libx264", "-bf", "0", "-g", "15", "out.mp4"],
            ["-nostdin", "-i", "in.mp4", "-bf", "2", "-g", "15", "out.mp4"],
            ["-nostdin", "-i", "in.mp4", "-bf", "0", "-g", "0", "out.mp4"],
            ["-nostdin", "-i", "bad\0path.mp4", "out.mp4"],
            ["-nostdin", "-i", "bad\npath.mp4", "out.mp4"],
        ]
        for bad in invalidArgLists {
            #expect(throws: BasaltError.self) { try CutsceneMasteringTilePlanner.validateFFmpegArguments(bad) }
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringTilePlanner.ffmpegEncodeArguments(for: plan, inputPath: "-vf", outputPath: "out.mp4")
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringTilePlanner.losslessConcatFFmpegArguments(concatListPath: "../escape.txt", outputPath: "out.mp4")
        }
    }

    @Test("Mastering planner rejects odd codec dimensions, nonzero bFrames, excessive overlap, and DJ-16 pre-allocation caps")
    func masteringPreAllocationAndCodecDimensionRejections() {
        let badBFrames = CutsceneMasteringTileConfig.CodecPolicy(bFrames: 2)
        let badGOP = CutsceneMasteringTileConfig.CodecPolicy(gopSize: 0)
        let badFrames = CutsceneMasteringTileConfig.CodecPolicy(frameCount: 50_000)
        let hugeOverlap = CutsceneMasteringTileConfig.TileLayout(rows: 2, cols: 2, inputOverlapPixels: 400)
        let invalidConfigs: [CutsceneMasteringTileConfig] = [
            CutsceneMasteringTileConfig(target: VideoDimensions(width: 1_921, height: 1_080)),
            CutsceneMasteringTileConfig(target: VideoDimensions(width: 1_920, height: 1_081)),
            CutsceneMasteringTileConfig(codecPolicy: badBFrames),
            CutsceneMasteringTileConfig(codecPolicy: badGOP),
            CutsceneMasteringTileConfig(codecPolicy: badFrames),
            CutsceneMasteringTileConfig(source: VideoDimensions(width: 2_048, height: 2_048), upscaleFactor: 4, target: VideoDimensions(width: 1_920, height: 1_080)),
            CutsceneMasteringTileConfig(source: VideoDimensions(width: Int.max / 2, height: 720), upscaleFactor: 4),
            CutsceneMasteringTileConfig(source: VideoDimensions(width: 640, height: 360), upscaleFactor: 2, target: VideoDimensions(width: 1_920, height: 1_080)),
            CutsceneMasteringTileConfig(tileLayout: hugeOverlap),
            CutsceneMasteringTileConfig(upscaleFactor: 3),
        ]
        for bad in invalidConfigs {
            #expect(throws: BasaltError.self) { _ = try CutsceneMasteringTilePlanner.plan(bad) }
        }
    }
}

extension W48CutsceneMasteringTests {
    private static func makeFourWeatherSegments(frameCount: Int = 160) -> ([String], [CutsceneManifestSegmentInput]) {
        let states = ["sunny", "golden", "night", "storm"]
        var segments: [CutsceneManifestSegmentInput] = []
        var seed: UInt64 = 1_000
        for state in states {
            let id = "\(state)_loop"
            let mode: CutsceneTransitionMode = state == "storm" ? .i2vCrossfade : .flf2vLoop
            let digest = CutsceneSceneManifestBuilder.sha256Hex(of: Data(id.utf8))
            let metrics = CutsceneSegmentQualityMetrics(nativeMotionMAE: 0.048, seamErrorL1: 0.002, retryCount: 0, finalSeed: seed, segmentSHA256: digest)
            segments.append(CutsceneManifestSegmentInput(edgeID: id, from: state, to: state, mode: mode, frameCount: frameCount, metrics: metrics))
            seed += 1_009
        }
        for from in states {
            for to in states where from != to {
                let id = "\(from)_to_\(to)"
                let digest = CutsceneSceneManifestBuilder.sha256Hex(of: Data(id.utf8))
                let metrics = CutsceneSegmentQualityMetrics(nativeMotionMAE: 0.072, seamErrorL1: 0.003, retryCount: 1, finalSeed: seed, segmentSHA256: digest)
                segments.append(CutsceneManifestSegmentInput(edgeID: id, from: from, to: to, mode: .flf2vTransition, frameCount: frameCount, metrics: metrics))
                seed += 1_009
            }
        }
        let stormDigest = CutsceneSceneManifestBuilder.sha256Hex(of: Data("storm_surge".utf8))
        let stormMetrics = CutsceneSegmentQualityMetrics(nativeMotionMAE: 0.142, seamErrorL1: 0.004, retryCount: 2, finalSeed: seed, segmentSHA256: stormDigest)
        segments.append(CutsceneManifestSegmentInput(edgeID: "storm_surge", from: "storm", to: "storm", mode: .i2vCrossfade, frameCount: frameCount, metrics: stormMetrics))
        return (states, segments)
    }

    @Test("Scene manifest builder validates 17-segment 4-weather-state graph, exact frame/PTS offsets, SHA-256 digests, and canonical scene.json")
    func seventeenSegmentFourWeatherStateSceneManifest() throws {
        let (states, segments) = Self.makeFourWeatherSegments(frameCount: 160)
        #expect(segments.count == 17)
        let request = CutsceneSceneManifestBuildRequest(
            sceneID: "coastal_lighthouse_v1",
            states: states,
            segments: segments,
            timebase: 30,
            gopSize: 15,
            requiredExtraSegmentIDs: ["storm_surge"]
        )
        let manifest = try CutsceneSceneManifestBuilder.build(request)
        #expect(manifest.manifestVersion == 1 && manifest.sceneID == "coastal_lighthouse_v1")
        #expect(manifest.segments.count == 17 && manifest.totalFrames == 2_720)
        #expect(abs(manifest.totalDurationSeconds - (2_720.0 / 30.0)) < 1e-12)
        #expect(manifest.stateGraph["sunny"]?.count == 4 && manifest.stateGraph["golden"]?.count == 4)
        #expect(manifest.stateGraph["night"]?.count == 4 && manifest.stateGraph["storm"]?.count == 5)

        for (index, seg) in manifest.segments.enumerated() {
            let expectedStart = index * 160
            let expectedEnd = expectedStart + 160
            #expect(seg.startFrame == expectedStart && seg.endFrame == expectedEnd && seg.frameCount == 160)
            #expect(abs(seg.startPTSSeconds - Double(expectedStart) / 30.0) < 1e-12)
            #expect(abs(seg.endPTSSeconds - Double(expectedEnd) / 30.0) < 1e-12)
            #expect(seg.idrFrames.first == expectedStart && seg.idrFrames.count == 11)
            #expect(CutsceneSceneManifestValidator.isValidSHA256Hex(seg.segmentSHA256))
            #expect(manifest.concatList.contains("file '\(seg.fileName)'\n"))
        }

        let jsonA = try CutsceneSceneManifestBuilder.encodeCanonicalJSON(manifest)
        let jsonB = try CutsceneSceneManifestBuilder.encodeCanonicalJSON(manifest)
        #expect(jsonA == jsonB)
        let decoded = try JSONDecoder().decode(CutsceneSceneGraphManifest.self, from: jsonA)
        #expect(decoded == manifest)
        try CutsceneSceneManifestBuilder.validate(decoded, requiredExtraSegmentIDs: ["storm_surge"])

        let rawObj = try JSONSerialization.jsonObject(with: jsonA)
        let rootObj = try #require(rawObj as? [String: Any])
        #expect(rootObj["scene_id"] as? String == "coastal_lighthouse_v1" && rootObj["total_frames"] as? Int == 2_720)
        #expect(rootObj["state_graph"] != nil && rootObj["concat_list"] != nil)

        let legacyScene = try manifest.toSceneManifest()
        #expect(legacyScene.edges.count == 17 && legacyScene.totalFrames == 2_720)
    }

    @Test("Scene manifest builder fails closed on missing loop, missing transition, missing storm segment, NaN metrics, bad SHA-256, and unsafe filenames")
    func manifestFailClosedRejections() throws {
        let (states, baseSegments) = Self.makeFourWeatherSegments(frameCount: 160)

        let missingLoop = baseSegments.filter { $0.edgeID != "sunny_loop" }
        #expect(throws: BasaltError.self) {
            let req = CutsceneSceneManifestBuildRequest(sceneID: "s1", states: states, segments: missingLoop, requiredExtraSegmentIDs: ["storm_surge"])
            _ = try CutsceneSceneManifestBuilder.build(req)
        }
        let missingTransition = baseSegments.filter { $0.edgeID != "golden_to_night" }
        #expect(throws: BasaltError.self) {
            let req = CutsceneSceneManifestBuildRequest(sceneID: "s1", states: states, segments: missingTransition, requiredExtraSegmentIDs: ["storm_surge"])
            _ = try CutsceneSceneManifestBuilder.build(req)
        }
        let missingStorm = baseSegments.filter { $0.edgeID != "storm_surge" }
        #expect(throws: BasaltError.self) {
            let req = CutsceneSceneManifestBuildRequest(sceneID: "s1", states: states, segments: missingStorm, requiredExtraSegmentIDs: ["storm_surge"])
            _ = try CutsceneSceneManifestBuilder.build(req)
        }

        var nanMAE = baseSegments
        nanMAE[0].metrics.nativeMotionMAE = .nan
        #expect(throws: BasaltError.self) { _ = try CutsceneSceneManifestBuilder.build(CutsceneSceneManifestBuildRequest(sceneID: "s1", states: states, segments: nanMAE)) }

        var infSeam = baseSegments
        infSeam[1].metrics.seamErrorL1 = .infinity
        #expect(throws: BasaltError.self) { _ = try CutsceneSceneManifestBuilder.build(CutsceneSceneManifestBuildRequest(sceneID: "s1", states: states, segments: infSeam)) }

        var badDigest = baseSegments
        badDigest[2].metrics.segmentSHA256 = "not_a_sha256"
        #expect(throws: BasaltError.self) { _ = try CutsceneSceneManifestBuilder.build(CutsceneSceneManifestBuildRequest(sceneID: "s1", states: states, segments: badDigest)) }

        for unsafeFile in ["../escape.mp4", "bad'quote.mp4", "-flag.mp4", "wrong.mov"] {
            var badFile = baseSegments
            badFile[3].fileName = unsafeFile
            #expect(throws: BasaltError.self) { _ = try CutsceneSceneManifestBuilder.build(CutsceneSceneManifestBuildRequest(sceneID: "s1", states: states, segments: badFile)) }
        }

        let validReq = CutsceneSceneManifestBuildRequest(sceneID: "s1", states: states, segments: baseSegments, requiredExtraSegmentIDs: ["storm_surge"])
        let validManifest = try CutsceneSceneManifestBuilder.build(validReq)
        let rawJSON = try CutsceneSceneManifestBuilder.encodeCanonicalJSON(validManifest)
        let parsedObj = try JSONSerialization.jsonObject(with: rawJSON)
        var obj = try #require(parsedObj as? [String: Any])
        obj["total_frames"] = 9_999
        let tamperedData = try JSONSerialization.data(withJSONObject: obj)
        let tampered = try JSONDecoder().decode(CutsceneSceneGraphManifest.self, from: tamperedData)
        #expect(throws: BasaltError.self) { try CutsceneSceneManifestBuilder.validate(tampered) }
        #expect(throws: BasaltError.self) { _ = try CutsceneSceneManifestBuilder.encodeCanonicalJSON(tampered) }
    }
}
