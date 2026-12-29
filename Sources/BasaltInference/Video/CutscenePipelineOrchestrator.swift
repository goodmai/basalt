import BasaltCore
import Foundation
import MLX

public struct CutsceneRGBImageBuffer: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let rgbPixels: [Float]

    public init(width: Int, height: Int, rgbPixels: [Float]) throws(BasaltError) {
        let (pixels, o1) = width.multipliedReportingOverflow(by: height)
        let (expected, o2) = pixels.multipliedReportingOverflow(by: 3)
        guard width >= 1, height >= 1, !o1, !o2, rgbPixels.count == expected else {
            throw .invalidRequestStructure(details: "cutscene image: invalid dimensions or pixel count for \(width)x\(height)")
        }
        guard rgbPixels.allSatisfy({ $0.isFinite && $0 >= 0.0 && $0 <= 1.0 }) else {
            throw .invalidRequestStructure(details: "cutscene image: pixel values must be finite in [0, 1]")
        }
        (self.width, self.height, self.rgbPixels) = (width, height, rgbPixels)
    }

    public func toMLXArray() -> MLXArray { MLXArray(rgbPixels, [height, width, 3]) }

    public static func fromMLXArray(_ array: MLXArray) throws(BasaltError) -> CutsceneRGBImageBuffer {
        guard array.ndim == 3, array.dim(2) == 3 else {
            throw .invalidRequestStructure(details: "cutscene image: expected [H, W, 3] tensor, got \(array.shape)")
        }
        let clamped = MLX.clip(array.asType(.float32), min: Float(0), max: Float(1))
        eval(clamped)
        return try CutsceneRGBImageBuffer(width: clamped.dim(1), height: clamped.dim(0), rgbPixels: clamped.asArray(Float.self))
    }
}

public struct CutsceneRGBFrameSequence: Sendable, Equatable {
    public let frameCount: Int
    public let width: Int
    public let height: Int
    public let rgbPixels: [Float]

    public init(frameCount: Int, width: Int, height: Int, rgbPixels: [Float]) throws(BasaltError) {
        let (px, o1) = width.multipliedReportingOverflow(by: height)
        let (totalPx, o2) = frameCount.multipliedReportingOverflow(by: px)
        let (expected, o3) = totalPx.multipliedReportingOverflow(by: 3)
        guard frameCount >= 2, width >= 1, height >= 1, !o1, !o2, !o3, rgbPixels.count == expected else {
            throw .invalidRequestStructure(details: "cutscene frames: invalid dimensions or pixel count")
        }
        guard rgbPixels.allSatisfy({ $0.isFinite && $0 >= 0.0 && $0 <= 1.0 }) else {
            throw .invalidRequestStructure(details: "cutscene frames: pixel values must be finite in [0, 1]")
        }
        (self.frameCount, self.width, self.height, self.rgbPixels) = (frameCount, width, height, rgbPixels)
    }

    public func toMLXArray() -> MLXArray { MLXArray(rgbPixels, [frameCount, height, width, 3]) }
}

public struct CutsceneOverlayInput: Sendable, Equatable {
    public let overlay: CutsceneRGBImageBuffer
    public let alpha: [Float]?
    public let warpSpec: SurfaceWarpSpec

    public init(overlay: CutsceneRGBImageBuffer, alpha: [Float]? = nil, warpSpec: SurfaceWarpSpec) {
        (self.overlay, self.alpha, self.warpSpec) = (overlay, alpha, warpSpec)
    }
}

public struct CutsceneMasterRequest: Sendable, Equatable {
    public let sceneID: String
    public let model: String
    public let vae: String
    public let dimensions: ImageDimensions
    public let steps: Int

    public init(sceneID: String, model: String, vae: String, dimensions: ImageDimensions, steps: Int) {
        (self.sceneID, self.model, self.vae, self.dimensions, self.steps) = (sceneID, model, vae, dimensions, steps)
    }
}

public struct CutsceneInpaintRequest: Sendable, Equatable {
    public let sceneID: String
    public let model: String
    public let denoise: Double
    public let composited: CutsceneRGBImageBuffer
    public let maskValues: [Float]

    public init(sceneID: String, model: String, denoise: Double, composited: CutsceneRGBImageBuffer, maskValues: [Float]) {
        (self.sceneID, self.model, self.denoise, self.composited, self.maskValues) = (sceneID, model, denoise, composited, maskValues)
    }
}

public struct CutsceneKeyframeRequest: Sendable, Equatable {
    public let sceneID: String
    public let model: String
    public let state: CutsceneStateArtifactRef
    public let masterImage: CutsceneRGBImageBuffer
    public let lockCameraAndMask: Bool

    public init(sceneID: String, model: String, state: CutsceneStateArtifactRef, masterImage: CutsceneRGBImageBuffer, lockCameraAndMask: Bool) {
        (self.sceneID, self.model, self.state, self.masterImage, self.lockCameraAndMask) = (sceneID, model, state, masterImage, lockCameraAndMask)
    }
}

public struct CutsceneSegmentRequest: Sendable, Equatable {
    public struct Target: Sendable, Equatable {
        public let sceneID: String
        public let model: String
        public let lora: String?
        public let canvas: VideoDimensions
        public let steps: Int

        public init(sceneID: String, model: String, lora: String?, canvas: VideoDimensions, steps: Int) {
            (self.sceneID, self.model, self.lora, self.canvas, self.steps) = (sceneID, model, lora, canvas, steps)
        }
    }

    public struct Attempt: Sendable, Equatable {
        public let seed: UInt64
        public let index: Int

        public init(seed: UInt64, index: Int) { (self.seed, self.index) = (seed, index) }
    }

    public let target: Target
    public let edge: CutsceneSegmentEdge
    public let artifact: CutsceneEdgeArtifactRef
    public let startKeyframe: CutsceneRGBImageBuffer
    public let endKeyframe: CutsceneRGBImageBuffer
    public let attempt: Attempt

    public var sceneID: String { target.sceneID }
    public var width: Int { target.canvas.width }
    public var height: Int { target.canvas.height }
    public var seed: UInt64 { attempt.seed }
    public var attemptIndex: Int { attempt.index }

    public init(
        target: Target, edge: CutsceneSegmentEdge, artifact: CutsceneEdgeArtifactRef,
        startKeyframe: CutsceneRGBImageBuffer, endKeyframe: CutsceneRGBImageBuffer, attempt: Attempt
    ) {
        self.target = target
        self.edge = edge
        self.artifact = artifact
        self.startKeyframe = startKeyframe
        self.endKeyframe = endKeyframe
        self.attempt = attempt
    }
}

public protocol CutsceneMasterImageProvider: Sendable {
    func generateMaster(_ request: CutsceneMasterRequest) async throws -> CutsceneRGBImageBuffer
    func inpaintOverlay(_ request: CutsceneInpaintRequest) async throws -> CutsceneRGBImageBuffer
}

extension CutsceneMasterImageProvider {
    public func inpaintOverlay(_ request: CutsceneInpaintRequest) async throws -> CutsceneRGBImageBuffer { request.composited }
}

public protocol CutsceneKeyframeProvider: Sendable {
    func generateKeyframe(_ request: CutsceneKeyframeRequest) async throws -> CutsceneRGBImageBuffer
}

public protocol CutsceneSegmentVideoProvider: Sendable {
    func generateSegment(_ request: CutsceneSegmentRequest) async throws -> CutsceneRGBFrameSequence
}

public protocol CutsceneTileUpscaleKernel: Sendable {
    func upscaleTile(_ tile: MLXArray, scaleFactor: Int) throws(BasaltError) -> MLXArray
}

public struct CutsceneBilinearTileUpscaler: CutsceneTileUpscaleKernel, Sendable {
    public init() {}

    public func upscaleTile(_ tile: MLXArray, scaleFactor: Int) throws(BasaltError) -> MLXArray {
        guard tile.ndim == 3, tile.dim(0) >= 1, tile.dim(1) >= 1, tile.dim(2) >= 1,
              CutsceneMasteringSpec.supportedUpscaleFactors.contains(scaleFactor) else {
            throw .invalidRequestStructure(details: "cutscene upscaler: invalid tile shape or scaleFactor \(scaleFactor)")
        }
        let source = tile.asType(.float32)
        if scaleFactor == 1 { return source }
        let passY = Self.resampleAxis(source, inputLength: source.dim(0), outputLength: source.dim(0) * scaleFactor, scale: scaleFactor, axis: 0)
        return Self.resampleAxis(passY, inputLength: source.dim(1), outputLength: source.dim(1) * scaleFactor, scale: scaleFactor, axis: 1)
    }

    private static func resampleAxis(_ tensor: MLXArray, inputLength: Int, outputLength: Int, scale: Int, axis: Int) -> MLXArray {
        let coords = (MLXArray.arange(outputLength, dtype: .float32) + Float(0.5)) / Float(scale) - Float(0.5)
        let clamped = MLX.clip(coords, min: Float(0), max: Float(inputLength - 1))
        let low = clamped.floor().asType(.int32)
        let high = MLX.minimum(low + Int32(1), Int32(inputLength - 1))
        let frac = (clamped - low.asType(.float32)).reshaped(axis == 0 ? [outputLength, 1, 1] : [1, outputLength, 1])
        return MLX.take(tensor, low, axis: axis) * (Float(1.0) - frac) + MLX.take(tensor, high, axis: axis) * frac
    }
}

public struct CutscenePipelineProviders: Sendable {
    public let master: any CutsceneMasterImageProvider
    public let keyframe: any CutsceneKeyframeProvider
    public let segment: any CutsceneSegmentVideoProvider
    public let tileUpscaler: any CutsceneTileUpscaleKernel

    public init(
        master: any CutsceneMasterImageProvider,
        keyframe: any CutsceneKeyframeProvider,
        segment: any CutsceneSegmentVideoProvider,
        tileUpscaler: any CutsceneTileUpscaleKernel = CutsceneBilinearTileUpscaler()
    ) {
        (self.master, self.keyframe, self.segment, self.tileUpscaler) = (master, keyframe, segment, tileUpscaler)
    }
}

public struct CutsceneExecutionOptions: Sendable {
    public var memoryProfile: CutsceneMemoryProfile
    public var postProcess: CutsceneMasteringSpec.PostProcessConfig?
    public var overlayInput: CutsceneOverlayInput?
    public var outputBaseDirectory: URL?
    public var flowSearchRadius: Int
    public var writeCombinedVideo: Bool

    public init(
        memoryProfile: CutsceneMemoryProfile = .default64GB,
        postProcess: CutsceneMasteringSpec.PostProcessConfig? = nil,
        overlayInput: CutsceneOverlayInput? = nil,
        outputBaseDirectory: URL? = nil,
        flowSearchRadius: Int = 2,
        writeCombinedVideo: Bool = true
    ) {
        self.memoryProfile = memoryProfile
        self.postProcess = postProcess
        self.overlayInput = overlayInput
        self.outputBaseDirectory = outputBaseDirectory
        self.flowSearchRadius = flowSearchRadius
        self.writeCombinedVideo = writeCombinedVideo
    }
}

public struct CutscenePipelineResult: Sendable, Equatable {
    public struct Artifacts: Sendable, Equatable {
        public let outputDirectory: URL
        public let manifestURL: URL
        public let combinedVideoURL: URL?
        public let layout: CutsceneSafeArtifactLayout

        public init(outputDirectory: URL, manifestURL: URL, combinedVideoURL: URL?, layout: CutsceneSafeArtifactLayout) {
            (self.outputDirectory, self.manifestURL, self.combinedVideoURL, self.layout) = (outputDirectory, manifestURL, combinedVideoURL, layout)
        }
    }

    public let sceneID: String
    public let artifacts: Artifacts
    public let plan: CutsceneTimelinePlan
    public let manifest: SceneManifest
    public let telemetry: [CutsceneStageTelemetry]

    public var outputDirectory: URL { artifacts.outputDirectory }
    public var manifestURL: URL { artifacts.manifestURL }
    public var combinedVideoURL: URL? { artifacts.combinedVideoURL }
    public var layout: CutsceneSafeArtifactLayout { artifacts.layout }

    public init(sceneID: String, artifacts: Artifacts, plan: CutsceneTimelinePlan, manifest: SceneManifest, telemetry: [CutsceneStageTelemetry]) {
        (self.sceneID, self.artifacts, self.plan, self.manifest, self.telemetry) = (sceneID, artifacts, plan, manifest, telemetry)
    }
}

struct CutsceneStreamContext {
    let graph: CutsceneGraphSpec
    let plan: CutsceneTimelinePlan
    let compose: CutsceneVideoComposeSpec?
    let layout: CutsceneSafeArtifactLayout
    let outDir: URL
    let options: CutsceneExecutionOptions
}

struct CutsceneAcceptedSegment {
    let edge: CutsceneSegmentEdge
    let planned: CutscenePlannedSegment
    let artifact: CutsceneEdgeArtifactRef
    let frames: MLXArray
    let nativeMotionMAE: Float
    let seamErrorL1: Float
    let retryCount: Int
    let finalSeed: UInt64
}

public actor CutscenePipelineOrchestrator {
    let providers: CutscenePipelineProviders

    public init(providers: CutscenePipelineProviders) { self.providers = providers }

    public static func tileGridPlan(for mastering: CutsceneMasteringSpec) throws(BasaltError) -> TileGridPlan {
        TileGridPlan(
            tileRows: mastering.tileGridRows,
            tileCols: mastering.tileGridCols,
            overlap: try mastering.inputTileOverlapPixels(),
            scaleFactor: mastering.upscaleFactor
        )
    }

    public static func defaultPostProcess(for spec: CutsceneVideoComposeSpec) -> CutsceneMasteringSpec.PostProcessConfig {
        CutsceneMasteringSpec.PostProcessConfig(
            temporalDenoiseStrength: spec.mastering.temporalDenoise == "hqdn3d_metal" ? 1.5 : 0.0,
            filmGrainStrength: spec.mastering.filmGrain == "35mm_subtle" ? 0.015 : 0.0
        )
    }

    public func execute(
        compose: ComposeSpec,
        options: CutsceneExecutionOptions = .init()
    ) async throws(BasaltError) -> CutscenePipelineResult {
        guard let cutsceneSpec = compose.cutsceneGraph else {
            throw .invalidRequestStructure(details: "cutscene: ComposeSpec '\(compose.name)' has no cutscene_graph")
        }
        let postProcess = options.postProcess ?? Self.defaultPostProcess(for: cutsceneSpec)
        let graph = try cutsceneSpec.sceneGraph(sceneID: compose.name, memoryProfile: options.memoryProfile, postProcess: postProcess)
        return try await execute(graph: graph, composeSpec: cutsceneSpec, options: options)
    }

    public func execute(
        graph: CutsceneGraphSpec,
        composeSpec: CutsceneVideoComposeSpec? = nil,
        options: CutsceneExecutionOptions = .init()
    ) async throws(BasaltError) -> CutscenePipelineResult {
        try Self.checkCancellation()
        let plan = try CutsceneGraphValidator.planTimeline(graph)
        let layout = try CutsceneSafeArtifactLayout(spec: graph, manifestFileName: composeSpec?.mastering.manifest ?? "scene.json")
        let outputDir = try Self.resolveOutputDirectory(graph.outputDirectory, base: options.outputBaseDirectory)
        let clearCache = graph.memoryProfile.strictPhasedTeardown
        defer { withTaskCancellationShield { if clearCache { Memory.clearCache() } } }

        let context = CutsceneStreamContext(
            graph: graph, plan: plan, compose: composeSpec, layout: layout, outDir: outputDir, options: options
        )
        let (master, s1) = try await runStage1Master(context)
        let (overlaid, s2) = try await runStage2Overlay(master: master, context: context)
        let (keyframes, s3) = try await runStage3Keyframes(master: overlaid, context: context)
        let (manifest, manifestURL, combinedURL, s4, s5) = try await streamSegmentsAndMaster(
            keyframes: keyframes,
            context: context
        )
        let artifacts = CutscenePipelineResult.Artifacts(
            outputDirectory: outputDir, manifestURL: manifestURL, combinedVideoURL: combinedURL, layout: layout
        )
        return CutscenePipelineResult(
            sceneID: plan.sceneID, artifacts: artifacts, plan: plan, manifest: manifest, telemetry: [s1, s2, s3, s4, s5]
        )
    }
}
