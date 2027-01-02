import Darwin
import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private actor W58ResidentUnloadTrigger {
    private var runner: PhasedVideoRunnerActor?
    private var cleanupWaiter: CheckedContinuation<Void, Never>?
    private var sawCleanup = false

    func attach(_ runner: PhasedVideoRunnerActor) {
        self.runner = runner
    }

    func onPhaseEvent(_ event: VideoPhaseLifecycleEvent) async {
        if event == .loaded(.denoising), let runner {
            await runner.unload()
        } else if event == .sessionCleanedUp {
            sawCleanup = true
            cleanupWaiter?.resume()
            cleanupWaiter = nil
        }
    }

    func waitForCleanup() async {
        if sawCleanup { return }
        await withCheckedContinuation { continuation in
            cleanupWaiter = continuation
        }
    }
}

private final class W58TwoLayerLinearFixture: Module {
    @ModuleInfo(key: "layers") var layers: [Linear]

    init(width: Int) {
        self._layers.wrappedValue = [Linear(width, width), Linear(width, width)]
        super.init()
    }
}

private final class W58SingleLinearFixture: Module {
    @ModuleInfo(key: "proj") var proj: Linear

    init(width: Int) {
        self._proj.wrappedValue = Linear(width, width)
        super.init()
    }
}

@Suite("W58 D4 cutscene, video muxer, and image defect regressions (#1805)", .serialized)
struct W58D4CutsceneImageDefectTests {
    @Test("CutsceneSafeArtifactLayout rejects same-file aliases, hard links, symlinks, and FIFOs while preserving target bytes")
    func stagedPublicationRejectsAliasesSymlinksAndFIFOs() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("w58-d4-stage-\(UUID().uuidString)")
        let outside = FileManager.default.temporaryDirectory.appendingPathComponent("w58-d4-outside-\(UUID().uuidString).txt")
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let marker = Data("marker-v1".utf8)
        let target = root.appendingPathComponent("scene.json")
        try marker.write(to: target)
        try Data("outside-secret".utf8).write(to: outside)

        #expect(throws: BasaltError.self) {
            _ = try CutsceneSafeArtifactLayout.publishStagedFile(tempName: "scene.json", to: "scene.json", in: root)
        }
        #expect(try Data(contentsOf: target) == marker)

        let hardLink = root.appendingPathComponent("hardlink.tmp")
        #expect(Darwin.link(target.path, hardLink.path) == 0)
        #expect(throws: BasaltError.self) {
            _ = try CutsceneSafeArtifactLayout.publishStagedFile(tempName: "hardlink.tmp", to: "scene.json", in: root)
        }
        #expect(try Data(contentsOf: target) == marker)
        #expect(try Data(contentsOf: hardLink) == marker)

        let symlinkStage = root.appendingPathComponent("sym.tmp")
        try FileManager.default.createSymbolicLink(at: symlinkStage, withDestinationURL: outside)
        #expect(throws: BasaltError.self) {
            _ = try CutsceneSafeArtifactLayout.publishStagedFile(tempName: "sym.tmp", to: "dest.json", in: root)
        }
        #expect(!FileManager.default.fileExists(atPath: root.appendingPathComponent("dest.json").path))

        let fifoStage = root.appendingPathComponent("pipe.tmp")
        #expect(Darwin.mkfifo(fifoStage.path, 0o600) == 0)
        #expect(throws: BasaltError.self) {
            _ = try CutsceneSafeArtifactLayout.publishStagedFile(tempName: "pipe.tmp", to: "dest.json", in: root)
        }

        let symlinkTarget = root.appendingPathComponent("out-link.json")
        try FileManager.default.createSymbolicLink(at: symlinkTarget, withDestinationURL: outside)
        #expect(throws: BasaltError.self) {
            _ = try CutsceneSafeArtifactLayout.writeContainedAtomic(Data("new".utf8), named: "out-link.json", in: root)
        }
        let entries = try FileManager.default.contentsOfDirectory(atPath: root.path)
        #expect(!entries.contains { $0.hasPrefix(".tmp-") })

        let published = try CutsceneSafeArtifactLayout.writeContainedAtomic(Data("good".utf8), named: "fresh.json", in: root)
        #expect(try Data(contentsOf: published) == Data("good".utf8))
    }

    @Test("AVVideoFrameBuffer, AVAssetWriterMP4Muxer, and CutsceneGraphValidator reject overflows and mismatched frames before deleting output")
    func muxerBoundsAndTimebaseValidation() async throws {
        #expect(throws: BasaltError.self) {
            _ = try AVVideoFrameBuffer(width: Int.max, height: 2, bgraBytes: Data())
        }
        let emptyFloats: [Float] = []
        #expect(throws: BasaltError.self) {
            _ = try AVVideoFrameBuffer.fromRGBFloats(emptyFloats.span, width: Int.max, height: 2)
        }

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("w58-d4-mux-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let existingOut = root.appendingPathComponent("existing.mp4")
        let sentinel = Data("keep-existing".utf8)
        try sentinel.write(to: existingOut)

        let frame2x2 = try AVVideoFrameBuffer(width: 2, height: 2, bgraBytes: Data(repeating: 128, count: 16))
        let mismatchSpec = AVMuxingSpec(dimensions: VideoDimensions(width: 4, height: 4), fps: 24)
        await #expect(throws: BasaltError.self) {
            try await AVAssetWriterMP4Muxer.muxToFile(frames: [frame2x2], audio: nil, spec: mismatchSpec, outputURL: existingOut)
        }
        #expect(try Data(contentsOf: existingOut) == sentinel)

        let hugeFPSSpec = AVMuxingSpec(dimensions: VideoDimensions(width: 2, height: 2), fps: Int(Int32.max) + 1)
        await #expect(throws: BasaltError.self) {
            try await AVAssetWriterMP4Muxer.muxToFile(frames: [frame2x2], audio: nil, spec: hugeFPSSpec, outputURL: existingOut)
        }
        #expect(try Data(contentsOf: existingOut) == sentinel)

        let badFPSProfile = CutsceneVideoEncodingProfile(
            dimensions: VideoDimensions(width: 64, height: 64),
            fps: Int(Int32.max) + 1
        )
        #expect(throws: BasaltError.self) { try badFPSProfile.validated() }

        let overflowProfile = CutsceneVideoEncodingProfile(
            dimensions: VideoDimensions(width: Int.max, height: 2),
            fps: 30
        )
        #expect(throws: BasaltError.self) { try overflowProfile.validated() }

        let badTimebaseEdge = CutsceneSegmentEdge(
            id: "idle_loop",
            startState: "idle",
            endState: "idle",
            mode: .flf2vLoop,
            timing: CutsceneSegmentEdge.Timing(
                rawFrameCount: 81,
                interpolationFactor: 2,
                timebase: CutsceneMasteringSpec.maxTargetFPS + 1,
                endpointRule: .halfOpenSharedEndpoint
            ),
            baseSeed: 100
        )
        let badGraph = CutsceneGraphSpec(
            sceneID: "timebase_guard",
            outputDirectory: root.path,
            canvas: CutsceneCanvasSpec(width: 640, height: 368, spatialDivisor: 16, temporalDivisor: 4),
            states: ["idle"],
            edges: [badTimebaseEdge]
        )
        #expect(throws: BasaltError.self) { try CutsceneGraphValidator.validate(badGraph) }
    }

    @Test("ImagePNGCodec rejects overflowing encode and target decode dimensions before allocating buffers")
    func imagePNGCodecDimensionBounds() throws {
        #expect(throws: BasaltError.self) {
            _ = try ImagePNGCodec.encodePixels([], dimensions: ImageDimensions(width: Int.max, height: 2), channels: 3)
        }
        let validPixels = [Float](repeating: 0.5, count: 4 * 4 * 4)
        let encoded = try ImagePNGCodec.encodePixels(
            validPixels,
            dimensions: ImageDimensions(width: 4, height: 4),
            channels: 4
        )
        #expect(encoded.hasAlpha)
        #expect(throws: BasaltError.self) {
            _ = try ImagePNGCodec.decodePixels(encoded.data, targetWidth: -1, targetHeight: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try ImagePNGCodec.decodePixels(encoded.data, targetWidth: Int.max, targetHeight: 2)
        }
        let decoded = try ImagePNGCodec.decodePixels(encoded.data)
        #expect(decoded.width == 4 && decoded.height == 4 && decoded.hasTransparency)
    }
}

extension W58D4CutsceneImageDefectTests {
    @Test("VideoGenerationRequest and ImageGenerationRequest reject non-finite or negative guidance, thresholds, previews, and boxes")
    func videoAndImageRequestNumericGuards() throws {
        let badVideoGuidances: [Double] = [.nan, .infinity, -.infinity, -0.5]
        for guidance in badVideoGuidances {
            #expect(throws: BasaltError.self) {
                _ = try VideoGenerationRequest(
                    model: "m",
                    prompt: "ocean",
                    config: VideoGenerationConfig(guidanceScale: guidance)
                )
            }
        }
        var badVideoPreview = VideoGenerationConfig()
        badVideoPreview.previewEverySteps = -1
        #expect(throws: BasaltError.self) {
            _ = try VideoGenerationRequest(model: "m", prompt: "ocean", config: badVideoPreview)
        }

        let badImageConfigs: [ImageGenerationConfig] = [
            ImageGenerationConfig(guidanceScale: .nan),
            ImageGenerationConfig(guidanceScale: .infinity),
            ImageGenerationConfig(guidanceScale: -1.0),
            ImageGenerationConfig(teacacheThreshold: .nan),
            ImageGenerationConfig(teacacheThreshold: .infinity),
            ImageGenerationConfig(teacacheThreshold: -0.1),
            ImageGenerationConfig(previewEverySteps: -2),
        ]
        for cfg in badImageConfigs {
            #expect(throws: BasaltError.self) {
                _ = try ImageGenerationRequest(model: "m", prompt: "basalt", config: cfg)
            }
        }

        var badAudio = ImageGenerationConfig()
        badAudio.audioStrength = .infinity
        #expect(throws: BasaltError.self) {
            _ = try ImageGenerationRequest(model: "m", prompt: "basalt", config: badAudio)
        }

        var badBox = ImageGenerationConfig()
        badBox.bboxLayout = [ImageBoundingBox(label: "rock", x: .nan, y: 0.1, width: 0.2, height: 0.2)]
        #expect(throws: BasaltError.self) {
            _ = try ImageGenerationRequest(model: "m", prompt: "basalt", config: badBox)
        }

        var negBox = ImageGenerationConfig()
        negBox.bboxLayout = [ImageBoundingBox(label: "rock", x: 0.1, y: 0.1, width: -0.2, height: 0.2)]
        #expect(throws: BasaltError.self) {
            _ = try ImageGenerationRequest(model: "m", prompt: "basalt", config: negBox)
        }

        let validVideo = try VideoGenerationRequest(
            model: "m",
            prompt: "ocean",
            config: VideoGenerationConfig(guidanceScale: 0.0, teacacheThreshold: 0.0)
        )
        #expect(validVideo.config.guidanceScale == 0.0)
        let validImage = try ImageGenerationRequest(
            model: "m",
            prompt: "basalt",
            config: ImageGenerationConfig(guidanceScale: 0.0, teacacheThreshold: 0.0, previewEverySteps: 0)
        )
        #expect(validImage.config.guidanceScale == 0.0)
    }
}

extension W58D4CutsceneImageDefectTests {
    @Test("Resident PhasedVideoRunnerActor clears stage modules when unload() runs across Phase 2 entry await")
    func residentPhasedVideoRunnerUnloadReentrancy() async throws {
        let trigger = W58ResidentUnloadTrigger()
        let runner = try PhasedVideoRunnerActor(
            identifier: "goodmai/LTX-2-MACaQ-4bit",
            options: .init(memoryTier: .gb128, phaseObserver: { await trigger.onPhaseEvent($0) })
        )
        await trigger.attach(runner)
        let request = try VideoGenerationRequest(
            model: "goodmai/LTX-2-MACaQ-4bit",
            prompt: "Tidal spray on black basalt",
            dimensions: VideoDimensions(width: 64, height: 64),
            temporal: VideoTemporalSpec(frames: 4, fps: 16, steps: 2)
        )
        var sawCancelled = false
        do {
            for try await _ in try await runner.generate(request) {}
        } catch let error as BasaltError {
            if case .inferenceError(let msg) = error, msg == "Cancelled" {
                sawCancelled = true
            }
        }
        await trigger.waitForCleanup()
        #expect(sawCancelled)
        #expect(!(await runner.hasResidentStageModules))
        let events = await runner.recordedPhaseEvents
        #expect(events.contains(.unloaded(.denoising)))
        #expect(events.last == .sessionCleanedUp)
    }

    @Test("Motion gate and cutscene kernels reject degenerate ROI origin, zero seedStride, float64, and complex64")
    func motionGateAndKernelDTypeGuards() throws {
        let degenerateROI = MotionGateThresholds(
            roi: NormalizedSurfaceRect(x: 1.0, y: 0.0, w: Float.leastNonzeroMagnitude, h: 1.0)
        )
        #expect(throws: BasaltError.self) { try degenerateROI.validated() }

        let zeroStride = MotionGateThresholds(seedStride: 0)
        #expect(throws: BasaltError.self) { try zeroStride.validated() }

        let validThresholds = MotionGateThresholds()
        let complexFrames = MLXArray.zeros([2, 4, 4, 3], dtype: .complex64)
        let float64Frames = Device.withDefaultDevice(.cpu) {
            let arr = MLXArray.zeros([2, 4, 4, 3], dtype: .float64)
            eval(arr)
            return arr
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMotionGateMetal.evaluate(
                frames: complexFrames,
                thresholds: validThresholds,
                baseSeed: 7,
                attempt: 0
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMotionGateMetal.evaluate(
                frames: float64Frames,
                thresholds: validThresholds,
                baseSeed: 7,
                attempt: 0
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneFrameInterpolator.interpolate2x(complexFrames)
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneFrameInterpolator.interpolate2x(float64Frames)
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.areaDownsample(
                MLXArray.zeros([4, 4, 3], dtype: .complex64),
                targetHeight: 2,
                targetWidth: 2
            )
        }
        let down = try CutsceneMasteringKernels.areaDownsample(
            MLXArray.ones([4, 4, 3], dtype: .float32) * Float(0.25),
            targetHeight: 2,
            targetWidth: 2
        )
        #expect(down.shape == [2, 2, 3])
    }

    @Test("FluxKlein and S3DiT align reference latents when patchSize is 4 and dimensions are not divisible by 32")
    func patchSize4ReferenceImageAlignment() async throws {
        let refPixels = [Float](repeating: 0.4, count: 16 * 16 * 3)
        let refPNG = try ImagePNGCodec.encodePixels(
            refPixels,
            dimensions: ImageDimensions(width: 16, height: 16),
            channels: 3
        ).data

        let cfg = ImageDiTConfig(
            modelID: "w58-patch4-ref",
            hiddenSize: 48,
            numHeads: 4,
            numLayers: 1,
            latentChannels: 16,
            patchSize: 4
        )
        let flux = FluxKleinSynthesizer(config: cfg)
        let s3 = S3DiTSynthesizer(config: cfg)

        for reuseKV in [true, false] {
            var genCfg = ImageGenerationConfig(guidanceScale: 2.0, seed: 44)
            genCfg.referenceImages = [refPNG]
            genCfg.reuseReferenceKV = reuseKV
            let request = try ImageGenerationRequest(
                model: "w58-patch4-ref",
                prompt: "volcanic basalt arch",
                dimensions: ImageDimensions(width: 80, height: 80),
                steps: 2,
                config: genCfg
            )
            let fluxOut = try await Self.collectImageArtifact(from: flux, request: request)
            let s3Out = try await Self.collectImageArtifact(from: s3, request: request)
            #expect(fluxOut.dimensions == ImageDimensions(width: 80, height: 80))
            #expect(s3Out.dimensions == ImageDimensions(width: 80, height: 80))
        }
    }

    private static func collectImageArtifact(
        from synth: any ImageSynthesizer,
        request: ImageGenerationRequest
    ) async throws -> ImageCompletedArtifact {
        var artifact: ImageCompletedArtifact?
        for try await event in try await synth.generate(request) {
            if case .completed(let done) = event {
                artifact = done
            }
        }
        return try #require(artifact)
    }
}

extension W58D4CutsceneImageDefectTests {
    @Test("Quantization loaders reject duplicate stripped MACaQ keys, install MXFP8 on partial arrays, and skip FIFO configs")
    func strictWeightLoaderMACaQDuplicatesAndMXFP8() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("w58-d4-quant-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let dupVAE = root.appendingPathComponent("dup-macaq/vae")
        try FileManager.default.createDirectory(at: dupVAE, withIntermediateDirectories: true)
        let dupJSON: [String: Any] = [
            "macaq_quantization": [
                "version": 1,
                "alpha": 0.5,
                "modules": [
                    "proj": ["bits": 4, "group_size": 32, "mode": "affine", "hadamard_block": 32],
                    "vae.proj": ["bits": 4, "group_size": 32, "mode": "affine", "hadamard_block": 32],
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: dupJSON)
            .write(to: dupVAE.appendingPathComponent("config.json"))
        var sawDuplicateError = false
        do {
            try ImageStrictWeightLoader.installQuantizationIfPresent(
                directory: root.appendingPathComponent("dup-macaq"),
                into: W58SingleLinearFixture(width: 32),
                vaeModule: W58SingleLinearFixture(width: 32),
                externalDecoderDirectory: nil,
                scaleModulePaths: []
            )
        } catch let BasaltError.weightsCorrupted(_, reason) {
            sawDuplicateError = reason.contains("duplicate module 'proj'")
        }
        #expect(sawDuplicateError)

        let mxfp8Dir = root.appendingPathComponent("mxfp8")
        try FileManager.default.createDirectory(at: mxfp8Dir, withIntermediateDirectories: true)
        let mxfp8JSON: [String: Any] = [
            "quantization": ["mode": "mxfp8", "bits": 8, "group_size": 32],
        ]
        try JSONSerialization.data(withJSONObject: mxfp8JSON)
            .write(to: mxfp8Dir.appendingPathComponent("config.json"))

        let partialMod = W58TwoLayerLinearFixture(width: 32)
        try ImageStrictWeightLoader.installQuantizationIfPresent(
            directory: mxfp8Dir,
            into: partialMod,
            vaeModule: nil,
            externalDecoderDirectory: nil,
            scaleModulePaths: ["layers.1"]
        )
        #expect(!(partialMod.layers[0] is any Quantized))
        let quantizedLayer = try #require(partialMod.layers[1] as? QuantizedLinear)
        #expect(quantizedLayer.mode == .mxfp8 && quantizedLayer.bits == 8 && quantizedLayer.groupSize == 32)

        let ltxMod = W58SingleLinearFixture(width: 32)
        try LTX25CheckpointSanitizer.installStandardQuantizedIfPresent(in: [mxfp8Dir], module: ltxMod)
        let ltxQuant = try #require(ltxMod.proj as? QuantizedLinear)
        #expect(ltxQuant.mode == .mxfp8 && ltxQuant.bits == 8 && ltxQuant.groupSize == 32)

        let fifoDir = root.appendingPathComponent("fifo-cfg")
        try FileManager.default.createDirectory(at: fifoDir, withIntermediateDirectories: true)
        #expect(Darwin.mkfifo(fifoDir.appendingPathComponent("config.json").path, 0o600) == 0)
        let untouched = W58SingleLinearFixture(width: 32)
        try LTX25CheckpointSanitizer.installStandardQuantizedIfPresent(in: [fifoDir], module: untouched)
        #expect(!(untouched.proj is any Quantized))
    }

    @Test("SeedVR2OneStepUpscaler rejects bad shapes, non-real float dtypes, and pixel-cap overflows before allocating")
    func seedVR2InputValidation() async throws {
        let upscaler = SeedVR2OneStepUpscaler(config: SeedVR2Config(hiddenSize: 16, numHeads: 4, numLayers: 1))
        await #expect(throws: BasaltError.self) {
            _ = try await upscaler.upscalePixels([0.5], shape: [1, 4, 4, 3], scaleFactor: 2)
        }
        await #expect(throws: BasaltError.self) {
            _ = try await upscaler.upscalePixels([], shape: [1, -1, 4, 3], scaleFactor: 2)
        }
        await #expect(throws: BasaltError.self) {
            _ = try await upscaler.upscalePixels([], shape: [Int.max, 2, 3], scaleFactor: 2)
        }
        #expect(throws: BasaltError.self) {
            try SeedVR2OneStepUpscaler.validateUpscaleTensor(
                MLXArray.zeros([1, 4, 4, 3], dtype: .complex64),
                scaleFactor: 2
            )
        }
        #expect(throws: BasaltError.self) {
            try SeedVR2OneStepUpscaler.validateUpscaleTensor(
                MLXArray.zeros([1, 0, 4, 3], dtype: .float32),
                scaleFactor: 2
            )
        }
        let valid = [Float](repeating: 0.25, count: 4 * 4 * 3)
        let (outPixels, outShape) = try await upscaler.upscalePixels(valid, shape: [1, 4, 4, 3], scaleFactor: 2)
        #expect(outShape == [1, 8, 8, 3] && outPixels.count == 8 * 8 * 3)
    }

    @Test("Causal3DVAEConfig matches spatialUpsampleStages for spatialScale 1, 2, 4, 8, and 16 and LTX25DenoiseGeometry uses asymmetric vaeScaleFactors")
    func causal3DVAEAndLTX25AsymmetricScaleFactors() throws {
        let pairs: [(Int, Int, Int)] = [(1, 1, 1), (1, 2, 2), (2, 4, 3), (4, 8, 4), (4, 16, 5)]
        for (tScale, sScale, expectedMultipliers) in pairs {
            let cfg = Causal3DVAEConfig(
                latentChannels: 4,
                baseChannels: 8,
                temporalScale: tScale,
                spatialScale: sScale
            )
            try cfg.validate()
            #expect(cfg.channelMultipliers.count == expectedMultipliers)
        }

        let cfg4 = Causal3DVAEConfig(latentChannels: 4, baseChannels: 8, temporalScale: 2, spatialScale: 4)
        let vae4 = Causal3DVAE(cfg4)
        let decoded = try vae4.decodeMonolithic(MLXArray.zeros([1, 2, 2, 2, 4], dtype: .float32))
        #expect(decoded.shape == [1, 3, 8, 8, 3])

        let request = try VideoGenerationRequest(
            model: "ltx-2.5",
            prompt: "basalt cliff",
            dimensions: VideoDimensions(width: 128, height: 128),
            temporal: VideoTemporalSpec(frames: 9, fps: 16, steps: 4)
        )
        let plan = VideoMemoryPlanner.plan(tier: .gb128, footprint: .standard24GB, directive: .relaxed)
        let (_, continuation) = AsyncThrowingStream<VideoGenerationEvent, any Error>.makeStream()
        defer { continuation.finish() }
        let ctx = LTX25RunContext(
            directory: FileManager.default.temporaryDirectory,
            request: request,
            plan: plan,
            expectedEpoch: 0,
            schedulerConfig: LTX25SchedulerConfig(),
            continuation: continuation
        )
        var realCfg = LTX25RealConfig.tiny()
        realCfg.vaeScaleFactors = [8, 16, 32]
        let geometry = LTX25DenoiseGeometry(ctx: ctx, realCfg: realCfg)
        #expect(geometry.fLat == 2)
        #expect(geometry.hLat == 8)
        #expect(geometry.wLat == 4)
    }
}
