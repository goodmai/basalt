import ArgumentParser
import AVFoundation
import Darwin
import Foundation
import MLX
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private actor StubCutsceneMasterProvider: CutsceneMasterImageProvider {
    private(set) var masterCalls: [CutsceneMasterRequest] = []
    private(set) var inpaintCalls: [CutsceneInpaintRequest] = []

    private let mismatch: CutscenePipelineStage?

    init(mismatch: CutscenePipelineStage? = nil) {
        self.mismatch = mismatch
    }

    func generateMaster(_ request: CutsceneMasterRequest) async throws -> CutsceneRGBImageBuffer {
        masterCalls.append(request)
        return try W42CutsceneFixtures.gradientImage(
            width: request.dimensions.width - (mismatch == .stage1Master ? 1 : 0),
            height: request.dimensions.height,
            bias: 0.45
        )
    }

    func inpaintOverlay(_ request: CutsceneInpaintRequest) async throws -> CutsceneRGBImageBuffer {
        inpaintCalls.append(request)
        if mismatch == .stage2OverlayInpaint {
            return try W42CutsceneFixtures.gradientImage(width: request.composited.width, height: request.composited.height - 1, bias: 0.4)
        }
        var pixels = request.composited.rgbPixels
        for idx in request.maskValues.indices where request.maskValues[idx] > 0.01 {
            pixels[idx * 3] = min(1.0, pixels[idx * 3] + 0.02)
        }
        return try CutsceneRGBImageBuffer(width: request.composited.width, height: request.composited.height, rgbPixels: pixels)
    }
}

private actor StubCutsceneKeyframeProvider: CutsceneKeyframeProvider {
    private(set) var requests: [CutsceneKeyframeRequest] = []

    func generateKeyframe(_ request: CutsceneKeyframeRequest) async throws -> CutsceneRGBImageBuffer {
        requests.append(request)
        let bias = 0.2 + 0.15 * Float(request.state.index % 4)
        return try W42CutsceneFixtures.gradientImage(
            width: request.masterImage.width,
            height: request.masterImage.height,
            bias: bias
        )
    }
}

private actor StubCutsceneSegmentProvider: CutsceneSegmentVideoProvider {
    private let failFirstAttemptEdgeIDs: Set<String>
    private let alwaysStatic: Bool
    private(set) var requests: [CutsceneSegmentRequest] = []

    init(failFirstAttemptEdgeIDs: Set<String> = [], alwaysStatic: Bool = false) {
        self.failFirstAttemptEdgeIDs = failFirstAttemptEdgeIDs
        self.alwaysStatic = alwaysStatic
    }

    func generateSegment(_ request: CutsceneSegmentRequest) async throws -> CutsceneRGBFrameSequence {
        requests.append(request)
        let shouldFreeze = alwaysStatic || (failFirstAttemptEdgeIDs.contains(request.edge.id) && request.attemptIndex == 0)
        if shouldFreeze {
            return try W42CutsceneFixtures.staticSequence(
                frameCount: request.edge.rawFrameCount,
                width: request.width,
                height: request.height,
                value: 0.4
            )
        }
        return try W42CutsceneFixtures.movingSequence(
            frameCount: request.edge.rawFrameCount,
            width: request.width,
            height: request.height,
            seed: request.seed
        )
    }
}

private struct SpyTileUpscaler: CutsceneTileUpscaleKernel, Sendable {
    let inner = CutsceneBilinearTileUpscaler()
    let expectedMaxInputDim: Int

    init(expectedMaxInputDim: Int) {
        self.expectedMaxInputDim = expectedMaxInputDim
    }

    func upscaleTile(_ tile: MLXArray, scaleFactor: Int) throws(BasaltError) -> MLXArray {
        guard tile.dim(0) <= expectedMaxInputDim, tile.dim(1) <= expectedMaxInputDim else {
            throw .invalidRequestStructure(details: "spy upscaler: tile \(tile.shape) exceeded single-scaled overlap bound \(expectedMaxInputDim)")
        }
        return try inner.upscaleTile(tile, scaleFactor: scaleFactor)
    }
}

private enum W42CutsceneFixtures {
    static let validSHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    static func tempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("w42-cutscene-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func gradientImage(width: Int, height: Int, bias: Float) throws -> CutsceneRGBImageBuffer {
        var rgb = [Float](repeating: 0, count: width * height * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let idx = (y * width + x) * 3
                let u = Float(x) / Float(max(1, width - 1))
                let v = Float(y) / Float(max(1, height - 1))
                rgb[idx] = min(1.0, max(0.0, bias * 0.5 + u * 0.4))
                rgb[idx + 1] = min(1.0, max(0.0, 0.25 + v * 0.5))
                rgb[idx + 2] = min(1.0, max(0.0, 0.7 - u * 0.3))
            }
        }
        return try CutsceneRGBImageBuffer(width: width, height: height, rgbPixels: rgb)
    }

    static func staticSequence(frameCount: Int, width: Int, height: Int, value: Float) throws -> CutsceneRGBFrameSequence {
        let pixels = [Float](repeating: value, count: frameCount * width * height * 3)
        return try CutsceneRGBFrameSequence(frameCount: frameCount, width: width, height: height, rgbPixels: pixels)
    }

    static func movingSequence(frameCount: Int, width: Int, height: Int, seed: UInt64) throws -> CutsceneRGBFrameSequence {
        var pixels = [Float](repeating: 0, count: frameCount * width * height * 3)
        let phase = Float(seed % 17) * 0.005
        for f in 0 ..< frameCount {
            let delta = Float(f) * 0.06
            for y in 0 ..< height {
                for x in 0 ..< width {
                    let idx = ((f * height + y) * width + x) * 3
                    let u = Float(x) / Float(max(1, width - 1))
                    pixels[idx] = min(1.0, 0.15 + delta + phase)
                    pixels[idx + 1] = min(1.0, 0.20 + delta * 0.8 + u * 0.1)
                    pixels[idx + 2] = min(1.0, 0.25 + delta * 0.6)
                }
            }
        }
        return try CutsceneRGBFrameSequence(frameCount: frameCount, width: width, height: height, rgbPixels: pixels)
    }

    static func makeCompactGraph(
        outputDirectory: String,
        states: [String] = ["sunny", "storm"],
        edges: [CutsceneSegmentEdge]? = nil,
        maxRetries: Int = 3
    ) -> CutsceneGraphSpec {
        let timing = CutsceneSegmentEdge.Timing(rawFrameCount: 5, interpolationFactor: 2, timebase: 30, endpointRule: .halfOpenSharedEndpoint)
        let resolvedEdges = edges ?? [
            CutsceneSegmentEdge(id: "loop_0", startState: states[0], endState: states[0], mode: .flf2vLoop, timing: timing, baseSeed: 100),
            CutsceneSegmentEdge(id: "transition_1", startState: states[0], endState: states[1], mode: .flf2vTransition, timing: timing, baseSeed: 5_000),
            CutsceneSegmentEdge(id: "loop_1", startState: states[1], endState: states[1], mode: .i2vCrossfade, timing: timing, baseSeed: 9_000),
        ]
        let policy = CutscenePipelinePolicy(
            motionGate: CutsceneMotionGatePolicy(minMAE: 0.012, maxMAE: 0.18, roi: .fullFrame, maxRetries: maxRetries, seedStride: 1_009),
            mastering: CutsceneMasteringSpec(
                upscaleFactor: 4,
                outputDimensions: VideoDimensions(width: 64, height: 64),
                tileGrid: CutsceneMasteringSpec.TileGrid(rows: 2, cols: 2, overlapPixels: 16),
                encoding: CutsceneMasteringSpec.EncodingConfig(targetFPS: 30, bFrames: 0, gopSize: 5, codec: "h264_videotoolbox_high"),
                postProcess: CutsceneMasteringSpec.PostProcessConfig(temporalDenoiseStrength: 1.5, filmGrainStrength: 0.015)
            ),
            memoryProfile: .default64GB
        )
        return CutsceneGraphSpec(
            sceneID: "w42_test_scene",
            outputDirectory: outputDirectory,
            canvas: CutsceneCanvasSpec(width: 32, height: 32, spatialDivisor: 16, temporalDivisor: 4),
            states: states,
            edges: resolvedEdges,
            policy: policy
        )
    }
}

@Suite("W42 5-Stage Cutscene Pipeline Orchestrator, Safe Keys, Manifest Continuity, and CLI (#1805)", .serialized)
struct W42CutsceneOrchestratorTests {
    @Test("5-stage orchestrator runs overlay warp, motion-gate retry #1->pass #2, RIFE 2x, tiled 4x upscale, HQDN3D, 35mm grain, closed-IDR mux, and scene.json reload")
    func fullFiveStageDeterministicPipelineWithRetryAndReload() async throws {
        let root = try W42CutsceneFixtures.tempDir("full")
        defer { try? FileManager.default.removeItem(at: root) }
        let outDir = root.appendingPathComponent("scene_out")
        let graph = W42CutsceneFixtures.makeCompactGraph(outputDirectory: outDir.path)

        let masterStub = StubCutsceneMasterProvider()
        let keyframeStub = StubCutsceneKeyframeProvider()
        let segmentStub = StubCutsceneSegmentProvider(failFirstAttemptEdgeIDs: ["loop_0"])
        let orchestrator = CutscenePipelineOrchestrator(
            providers: CutscenePipelineProviders(master: masterStub, keyframe: keyframeStub, segment: segmentStub)
        )
        let emblem = try W42CutsceneFixtures.gradientImage(width: 16, height: 16, bias: 0.9)
        let overlay = CutsceneOverlayInput(
            overlay: emblem,
            alpha: [Float](repeating: 0.85, count: 16 * 16),
            warpSpec: SurfaceWarpSpec(
                targetRect: NormalizedSurfaceRect(x: 0.25, y: 0.25, w: 0.5, h: 0.5),
                parabolaCurvature: 0.08, opacity: 0.9, featherPixels: 2
            )
        )
        let result = try await orchestrator.execute(graph: graph, options: CutsceneExecutionOptions(overlayInput: overlay, flowSearchRadius: 1))

        #expect(result.telemetry.map(\.stage) == CutscenePipelineStage.allCases)
        #expect(result.telemetry[1].itemsProcessed == 1 && result.telemetry[2].itemsProcessed == 2)
        #expect(result.telemetry[3].itemsProcessed == 3 && result.telemetry[3].retryCount == 1)
        #expect(result.manifest.totalFrames == 24 && result.manifest.edges.count == 3)
        #expect(result.manifest.edges[0].idrFrames == [0, 5])
        #expect(result.manifest.edges[1].idrFrames == [8, 13])
        #expect(result.manifest.edges[2].idrFrames == [16, 21])
        #expect(result.manifest.edges[0].retryCount == 1 && result.manifest.edges[0].finalSeed == 1_109)
        #expect(result.manifest.edges[1].retryCount == 0 && result.manifest.edges[1].finalSeed == 5_000)
        #expect(result.manifest.edges[2].retryCount == 0 && result.manifest.edges[2].finalSeed == 9_000)
        #expect(await masterStub.inpaintCalls.count == 1)
        let loop0Seeds = await segmentStub.requests.filter { $0.edge.id == "loop_0" }.map(\.seed)
        #expect(loop0Seeds == [100, 1_109])

        for name in ["master.png", "master_overlay.png", "master_mask.png", "state_000.png", "state_001.png", "edge_000.mp4", "edge_001.mp4", "edge_002.mp4", "scene.mp4", "scene.json"] {
            #expect(PosixIO.isRegularFile(path: result.outputDirectory.appendingPathComponent(name).path))
        }
        let reloaded = try CutsceneSceneManifestStore.load(from: result.manifestURL, plan: result.plan, verifySegmentFiles: true)
        #expect(reloaded == result.manifest)

        let combinedURL = try #require(result.combinedVideoURL)
        let asset = AVURLAsset(url: combinedURL)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let playable = try await asset.load(.isPlayable)
        #expect(tracks.count == 1 && playable)
        let natural = try await tracks[0].load(.naturalSize)
        #expect(Int(natural.width) == 64 && Int(natural.height) == 64)

        let cliVerify = try CutsceneCommand.VerifyManifest.verify(manifestPath: result.manifestURL.path, checkFiles: true)
        #expect(cliVerify.valid && cliVerify.edgeCount == 3 && cliVerify.totalFrames == 24 && cliVerify.checkedFiles)

        let tamperedURL = result.outputDirectory.appendingPathComponent("edge_000.mp4")
        try Data("tampered".utf8).write(to: tamperedURL, options: .atomic)
        #expect(throws: BasaltError.self) {
            _ = try CutsceneSceneManifestStore.load(from: result.manifestURL, plan: result.plan, verifySegmentFiles: true)
        }
    }

    @Test("Malicious state labels like '../../evil' and 'golden/hour' map strictly to numbered state_000.png and state_001.png inside outputDirectory")
    func maliciousStateLabelsStayStrictlyIsolatedToNumberedKeys() async throws {
        let root = try W42CutsceneFixtures.tempDir("safe-keys")
        defer { try? FileManager.default.removeItem(at: root) }
        let outDir = root.appendingPathComponent("nested/scene_dir")
        let timing = CutsceneSegmentEdge.Timing(rawFrameCount: 5, interpolationFactor: 2, timebase: 30, endpointRule: .halfOpenSharedEndpoint)
        let evilStates = ["../../evil", "golden/hour"]
        let edges = [
            CutsceneSegmentEdge(id: "edge_main", startState: evilStates[0], endState: evilStates[1], mode: .flf2vTransition, timing: timing, baseSeed: 77),
        ]
        let graph = W42CutsceneFixtures.makeCompactGraph(outputDirectory: outDir.path, states: evilStates, edges: edges)
        let orchestrator = CutscenePipelineOrchestrator(
            providers: CutscenePipelineProviders(
                master: StubCutsceneMasterProvider(),
                keyframe: StubCutsceneKeyframeProvider(),
                segment: StubCutsceneSegmentProvider()
            )
        )
        let result = try await orchestrator.execute(graph: graph, options: CutsceneExecutionOptions(flowSearchRadius: 1, writeCombinedVideo: false))

        #expect(result.layout.states.map(\.safeKey) == ["state_000", "state_001"])
        #expect(result.layout.states.map(\.fileName) == ["state_000.png", "state_001.png"])
        #expect(result.layout.edges.map(\.fileName) == ["edge_000.mp4"])
        #expect(PosixIO.isRegularFile(path: result.outputDirectory.appendingPathComponent("state_000.png").path))
        #expect(PosixIO.isRegularFile(path: result.outputDirectory.appendingPathComponent("state_001.png").path))
        #expect(!FileManager.default.fileExists(atPath: root.appendingPathComponent("evil.png").path))
        #expect(!FileManager.default.fileExists(atPath: result.outputDirectory.appendingPathComponent("golden").path))

        let outside = root.appendingPathComponent("outside.json")
        try Data("{}".utf8).write(to: outside)
        let symlinkManifest = result.outputDirectory.appendingPathComponent("link.json")
        #expect(Darwin.symlink(outside.path, symlinkManifest.path) == 0)
        #expect(throws: BasaltError.self) {
            _ = try CutsceneSceneManifestStore.load(from: symlinkManifest)
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneSceneManifestStore.save(result.manifest, named: "link.json", in: result.outputDirectory)
        }
    }
}

extension W42CutsceneOrchestratorTests {
    @Test("Tile-grid overlap scales once from output pixels to input pixels and never double-scales inside tiledUpscale")
    func tileGridOverlapScalesOnceNeverDoubleScaled() throws {
        let mastering4x = CutsceneMasteringSpec(
            upscaleFactor: 4,
            outputDimensions: VideoDimensions(width: 1_920, height: 1_080),
            tileGrid: CutsceneMasteringSpec.TileGrid(rows: 2, cols: 2, overlapPixels: 64)
        )
        let plan4x = try CutscenePipelineOrchestrator.tileGridPlan(for: mastering4x)
        #expect(plan4x == TileGridPlan(tileRows: 2, tileCols: 2, overlap: 16, scaleFactor: 4))

        let mastering2x = CutsceneMasteringSpec(
            upscaleFactor: 2,
            outputDimensions: VideoDimensions(width: 1_280, height: 720),
            tileGrid: CutsceneMasteringSpec.TileGrid(rows: 2, cols: 2, overlapPixels: 32)
        )
        #expect(try CutscenePipelineOrchestrator.tileGridPlan(for: mastering2x).overlap == 16)

        let mastering1x1 = CutsceneMasteringSpec(
            upscaleFactor: 4,
            outputDimensions: VideoDimensions(width: 1_280, height: 720),
            tileGrid: CutsceneMasteringSpec.TileGrid(rows: 1, cols: 1, overlapPixels: 64)
        )
        #expect(try CutscenePipelineOrchestrator.tileGridPlan(for: mastering1x1).overlap == 0)

        let frame = MLXArray.ones([64, 64, 3], dtype: .float32) * Float(0.5)
        let spy = SpyTileUpscaler(expectedMaxInputDim: 40)
        let upscaled = try CutsceneMasteringKernels.tiledUpscale(frame, plan: plan4x) { tile throws(BasaltError) in
            try spy.upscaleTile(tile, scaleFactor: plan4x.scaleFactor)
        }
        #expect(upscaled.shape == [256, 256, 3])
    }

    @Test("Streaming single-frame HQDN3D matches full-clip CutsceneMasteringKernels.temporalDenoiseHQDN3D within 1e-5")
    func streamingDenoiseMatchesBatchHQDN3DParity() throws {
        let base = MLXArray([Float](repeating: 0.45, count: 8 * 8 * 8 * 3), [8, 8, 8, 3])
        let noise = MLXRandom.normal([8, 8, 8, 3], dtype: .float32, key: MLXRandom.key(4242)) * Float(0.08)
        let noisy = MLX.clip(base + noise, min: Float(0), max: Float(1))
        let strength: Float = 1.5
        let batch = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(noisy, lumaSpatial: strength * 0.5, lumaTemporal: strength)
        var prev: MLXArray?
        var streamedFrames: [MLXArray] = []
        for idx in 0 ..< 8 {
            streamedFrames.append(
                try CutscenePipelineOrchestrator.streamDenoiseFrame(noisy[idx ..< (idx + 1)], previousDenoised: &prev, strength: strength)
            )
        }
        let streamed = MLX.concatenated(streamedFrames, axis: 0)
        let maxDiff = MLX.max(MLX.abs(batch - streamed)).item(Float.self)
        #expect(maxDiff < 1e-5)
    }

    @Test("Corrupt scene.json manifests with empty ranges, reversed ticks, gaps, overlaps, bad digests, or plan drift are rejected on write, load, and CLI")
    func corruptSceneManifestRejectionMatrix() async throws {
        let root = try W42CutsceneFixtures.tempDir("corrupt")
        defer { try? FileManager.default.removeItem(at: root) }
        let graph = W42CutsceneFixtures.makeCompactGraph(outputDirectory: root.path)
        let plan = try CutsceneGraphValidator.planTimeline(graph)
        let validEdges = zip(graph.edges, plan.segments).map { edge, seg in
            CutsceneSegmentProvenance(
                edge: edge, tickRange: seg.tickRange, idrFrames: seg.idrFrames,
                metrics: CutsceneSegmentQualityMetrics(nativeMotionMAE: 0.05, seamErrorL1: 0.01, retryCount: 0, finalSeed: seg.seedSchedule[0], segmentSHA256: W42CutsceneFixtures.validSHA)
            )
        }
        let validManifest = SceneManifest(sceneID: plan.sceneID, timebase: plan.timebase, totalFrames: plan.totalFrames, edges: validEdges)
        try CutsceneSceneManifestValidator.validate(validManifest, against: plan)

        let mutations: [(String, (inout SceneManifest) -> Void)] = [
            ("empty_range", { $0.edges[0].startTick = 0; $0.edges[0].endTick = 0 }),
            ("reversed_ticks", { $0.edges[0].startTick = 8; $0.edges[0].endTick = 4 }),
            ("negative_start", { $0.edges[0].startTick = -1; $0.edges[0].endTick = 8 }),
            ("timeline_gap", { $0.edges[1].startTick = 10; $0.edges[1].endTick = 18; $0.edges[1].idrFrames = [10, 14] }),
            ("overlap", { $0.edges[1].startTick = 6; $0.edges[1].endTick = 14; $0.edges[1].idrFrames = [6, 10] }),
            ("total_mismatch", { $0.totalFrames = 99 }),
            ("empty_edges", { $0.edges = [] }),
            ("bad_sha", { $0.edges[0].segmentSHA256 = "short-hex" }),
            ("missing_boundary_idr", { $0.edges[0].idrFrames = [1, 4] }),
        ]
        for (name, mutate) in mutations {
            var bad = validManifest
            mutate(&bad)
            #expect(throws: BasaltError.self, "Expected save rejection for \(name)") {
                _ = try CutsceneSceneManifestStore.save(bad, named: "\(name).json", in: root)
            }
            let rawData = try JSONEncoder().encode(bad)
            let rawURL = root.appendingPathComponent("raw_\(name).json")
            try rawData.write(to: rawURL)
            #expect(throws: BasaltError.self, "Expected load rejection for \(name)") {
                _ = try CutsceneSceneManifestStore.load(from: rawURL)
            }
            let cmd = try CutsceneCommand.VerifyManifest.parse([rawURL.path])
            await #expect(throws: ExitCode.self, "Expected CLI non-zero exit for \(name)") {
                try await cmd.run()
            }
        }

        var driftedSeed = validManifest
        driftedSeed.edges[0].finalSeed = 999_999
        #expect(throws: BasaltError.self) {
            try CutsceneSceneManifestValidator.validate(driftedSeed, against: plan)
        }
    }
}

extension W42CutsceneOrchestratorTests {
    @Test("CutsceneCommand plan validates Compose v2.3 YAML, outputs timeline and UMA profile, and fails on tight UMA budget")
    func cutsceneCommandPlanAndExhaustedMotionGate() async throws {
        let root = try W42CutsceneFixtures.tempDir("cli-plan")
        defer { try? FileManager.default.removeItem(at: root) }
        let preset = try #require(ComposeProfileCatalog.cutsceneVideoPresets.first { $0.tier == .gb24 })
        let yamlURL = root.appendingPathComponent("cutscene-24gb.yaml")
        try Data(preset.graphYAML.utf8).write(to: yamlURL)

        let report = try CutsceneCommand.Plan.buildPlanReport(composePath: yamlURL.path)
        #expect(report.sceneID == preset.id)
        #expect(report.composeVersion == "2.3")
        #expect(report.umaSummary.fits && report.umaSummary.hostUMAGiB == 24)
        #expect(report.tileInputOverlapPixels == 16)
        #expect(report.artifactLayout.states.map(\.fileName) == ["state_000.png", "state_001.png", "state_002.png", "state_003.png"])
        #expect(report.timeline.edgesCountMatchesLayout(report.artifactLayout))

        let oomCmd = try CutsceneCommand.Plan.parse([yamlURL.path, "--host-uma-gb", "8"])
        await #expect(throws: ExitCode.self) {
            try await oomCmd.run()
        }

        let noGraphSpec = ComposeSpec(name: "plain", models: ["a": ComposeSpec.Model(source: .local("repo"))], answer: "a")
        let composeCheckOrch = CutscenePipelineOrchestrator(
            providers: CutscenePipelineProviders(
                master: StubCutsceneMasterProvider(),
                keyframe: StubCutsceneKeyframeProvider(),
                segment: StubCutsceneSegmentProvider()
            )
        )
        await #expect(throws: BasaltError.self) {
            _ = try await composeCheckOrch.execute(compose: noGraphSpec)
        }

        let exhaustDir = root.appendingPathComponent("exhaust")
        let graph = W42CutsceneFixtures.makeCompactGraph(outputDirectory: exhaustDir.path, maxRetries: 2)
        let segmentStub = StubCutsceneSegmentProvider(alwaysStatic: true)
        let orchestrator = CutscenePipelineOrchestrator(
            providers: CutscenePipelineProviders(
                master: StubCutsceneMasterProvider(),
                keyframe: StubCutsceneKeyframeProvider(),
                segment: segmentStub
            )
        )
        await #expect(throws: BasaltError.self) {
            _ = try await orchestrator.execute(graph: graph, options: CutsceneExecutionOptions(flowSearchRadius: 1))
        }
        let seeds = await segmentStub.requests.map(\.seed)
        #expect(seeds == [100, 1_109, 2_118])
        #expect(!FileManager.default.fileExists(atPath: exhaustDir.appendingPathComponent("scene.json").path))
    }
}

private extension CutsceneTimelinePlan {
    func edgesCountMatchesLayout(_ layout: CutsceneSafeArtifactLayout) -> Bool {
        segments.count == layout.edges.count && totalFrames > 0
    }
}

extension W42CutsceneOrchestratorTests {
    @Test("Transition seam compares the last frame to the resized destination, loops compare to the first")
    func transitionReferenceUsesDestination() throws {
        let edges = W42CutsceneFixtures.makeCompactGraph(outputDirectory: "scene").edges
        let transition = try #require(edges.first { $0.startState != $0.endState })
        let loop = try #require(edges.first { $0.startState == $0.endState })
        let canvas = VideoDimensions(width: 8, height: 8)
        let frames = MLXArray([Float](repeating: 0, count: 192) + [Float](repeating: 1, count: 192), [2, 8, 8, 3])
        for (width, height) in [(4, 4), (4, 12), (12, 4), (8, 8), (16, 16)] {
            let frame = try CutsceneRGBImageBuffer(width: width, height: height, rgbPixels: [Float](repeating: 1, count: width * height * 3))
            for edge in [loop, transition] {
                let reference = try CutscenePipelineOrchestrator.referenceEndFrame(edge: edge, endKeyframe: frame, canvas: canvas)
                let isLoop = edge.startState == edge.endState
                #expect((reference == nil) == isLoop)
                let result = try CutsceneMotionGateMetal.evaluate(
                    frames: frames, referenceEndFrame: reference, thresholds: MotionGateThresholds(), baseSeed: 0, attempt: 0
                )
                #expect(abs(result.seamErrorL1 - (isLoop ? 1 : 0)) < 1e-5)
            }
        }
        let tiny = try W42CutsceneFixtures.gradientImage(width: 4, height: 4, bias: 0.5)
        #expect(throws: BasaltError.self) {
            _ = try CutscenePipelineOrchestrator.referenceEndFrame(
                edge: transition, endKeyframe: tiny, canvas: VideoDimensions(width: Int.max, height: 8)
            )
        }
    }

    @Test("Unexpected master or overlay dimensions stop before publishing the affected image", arguments: [
        CutscenePipelineStage.stage1Master, .stage2OverlayInpaint,
    ])
    func providerShapeMismatch(_ stage: CutscenePipelineStage) async throws {
        let root = try W42CutsceneFixtures.tempDir("shape")
        defer { try? FileManager.default.removeItem(at: root) }
        let graph = W42CutsceneFixtures.makeCompactGraph(outputDirectory: root.path)
        let keyframes = StubCutsceneKeyframeProvider()
        let orchestrator = CutscenePipelineOrchestrator(providers: CutscenePipelineProviders(
            master: StubCutsceneMasterProvider(mismatch: stage), keyframe: keyframes, segment: StubCutsceneSegmentProvider()
        ))
        let overlay = try W42CutsceneFixtures.gradientImage(width: 16, height: 16, bias: 0.6)
        let input = CutsceneOverlayInput(overlay: overlay, warpSpec: SurfaceWarpSpec(targetRect: .fullFrame))
        let isMaster = stage == .stage1Master
        do {
            _ = try await orchestrator.execute(graph: graph, options: CutsceneExecutionOptions(overlayInput: input))
            Issue.record("Provider shape mismatch accepted")
        } catch BasaltError.invalidRequestStructure(let details) {
            let name = isMaster ? "stage1" : "stage2"
            #expect(details == "cutscene \(name): provider image dimensions do not match request")
        }
        #expect(await keyframes.requests.isEmpty)
        let names = try FileManager.default.contentsOfDirectory(atPath: root.path)
        #expect(names.contains("master.png") == !isMaster)
        #expect(!names.contains("master_overlay.png"))
        #expect(!names.contains("master_mask.png"))
    }
}
