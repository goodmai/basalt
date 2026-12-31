import BasaltCore
import Foundation
import MLX

public struct CutsceneDAGNode: Sendable, Codable, Equatable, Hashable, Identifiable {
    public let id, modelRef, outputArtifact: String
    public let stage: CutscenePipelineStage
    public let dependencies: [String]
    public let clearsCacheAfter: Bool

    public init(id: String, stage: CutscenePipelineStage, dependencies: [String], modelRef: String, outputArtifact: String, clearsCacheAfter: Bool) {
        (self.id, self.stage, self.dependencies, self.modelRef, self.outputArtifact, self.clearsCacheAfter) = (id, stage, dependencies, modelRef, outputArtifact, clearsCacheAfter)
    }
}

public struct CutsceneStageExecutionPlan: Sendable, Codable, Equatable, Hashable {
    public let sceneID, hardwareProfileID: String
    public let stages: [CutscenePipelineStage]
    public let nodes: [CutsceneDAGNode]
    public let timeline: CutsceneTimelinePlan
    public let masteringTiles: CutsceneMasteringTilePlan

    public var totalEstimatedFrames: Int { timeline.totalFrames }
    public var totalEstimatedDurationSeconds: Double {
        timeline.timebase > 0 ? Double(timeline.totalFrames) / Double(timeline.timebase) : 0.0
    }

    public init(sceneID: String, hardwareProfileID: String, stages: [CutscenePipelineStage], nodes: [CutsceneDAGNode], timeline: CutsceneTimelinePlan, masteringTiles: CutsceneMasteringTilePlan) {
        (self.sceneID, self.hardwareProfileID, self.stages, self.nodes, self.timeline, self.masteringTiles) = (sceneID, hardwareProfileID, stages, nodes, timeline, masteringTiles)
    }

    public func isTopologicallyOrdered() -> Bool {
        var completed: Set<String> = []
        completed.reserveCapacity(nodes.count)
        for node in nodes {
            for dep in node.dependencies where !completed.contains(dep) { return false }
            if !completed.insert(node.id).inserted { return false }
        }
        return true
    }

    public func nodes(in stage: CutscenePipelineStage) -> [CutsceneDAGNode] {
        nodes.filter { $0.stage == stage }
    }
}

public struct CutsceneDryRunStageRecord: Sendable, Codable, Equatable, Hashable {
    public let stage: CutscenePipelineStage
    public let nodeCount, itemsProduced, totalRetries: Int
    public let cacheCleared: Bool

    public init(stage: CutscenePipelineStage, nodeCount: Int, itemsProduced: Int, totalRetries: Int = 0, cacheCleared: Bool = false) {
        (self.stage, self.nodeCount, self.itemsProduced, self.totalRetries, self.cacheCleared) = (stage, nodeCount, itemsProduced, totalRetries, cacheCleared)
    }
}

public struct CutsceneDryRunSegmentResult: Sendable, Codable, Equatable, Hashable {
    public let segmentID, digestSHA256: String
    public let from, to: CutsceneWeatherState
    public let mode: CutsceneTransitionMode
    public let emittedFrames, retriesUsed: Int
    public let oceanMAE: Double
    public let finalSeed: UInt64

    public init(segment: CutsceneSegmentSpec, emittedFrames: Int, oceanMAE: Double, retriesUsed: Int, finalSeed: UInt64, digestSHA256: String) {
        (self.segmentID, self.from, self.to, self.mode) = (segment.id, segment.from, segment.to, segment.mode)
        (self.emittedFrames, self.oceanMAE, self.retriesUsed, self.finalSeed, self.digestSHA256) = (emittedFrames, oceanMAE, retriesUsed, finalSeed, digestSHA256)
    }
}

public struct CutsceneDryRunExecutionReport: Sendable, Codable, Equatable, Hashable {
    public let plan: CutsceneStageExecutionPlan
    public let stageRecords: [CutsceneDryRunStageRecord]
    public let segmentResults: [CutsceneDryRunSegmentResult]
    public let document: CutsceneSceneGraphDocument
    public let sceneJSON: Data
    public let sceneJSONURL: URL?

    public var manifest: CutsceneSceneGraphManifest { document.manifest }

    public init(plan: CutsceneStageExecutionPlan, stageRecords: [CutsceneDryRunStageRecord], segmentResults: [CutsceneDryRunSegmentResult], document: CutsceneSceneGraphDocument, sceneJSON: Data, sceneJSONURL: URL?) {
        (self.plan, self.stageRecords, self.segmentResults, self.document, self.sceneJSON, self.sceneJSONURL) = (plan, stageRecords, segmentResults, document, sceneJSON, sceneJSONURL)
    }
}

public struct CutsceneSyntheticExecutionOptions: Sendable, Equatable {
    public static let defaultSyntheticDimensions = VideoDimensions(width: 16, height: 16)
    public var syntheticDimensions: VideoDimensions
    public var syntheticRawFrames: Int
    public var forcedStaticAttemptsBySegmentID: [String: Int]
    public var outputDirectoryURL: URL?
    public var memoryProfile: CutsceneMemoryProfile?

    public init(syntheticDimensions: VideoDimensions = Self.defaultSyntheticDimensions, syntheticRawFrames: Int = 5, forcedStaticAttemptsBySegmentID: [String: Int] = [:], outputDirectoryURL: URL? = nil, memoryProfile: CutsceneMemoryProfile? = nil) {
        (self.syntheticDimensions, self.syntheticRawFrames, self.forcedStaticAttemptsBySegmentID, self.outputDirectoryURL, self.memoryProfile) = (syntheticDimensions, syntheticRawFrames, forcedStaticAttemptsBySegmentID, outputDirectoryURL, memoryProfile)
    }
}

private struct DryRunSegmentBundle {
    let segmentResults: [CutsceneDryRunSegmentResult]
    let manifestInputs: [CutsceneManifestSegmentInput]
    let totalRetries: Int
    let clearCache: Bool
}

public enum CutsceneGraphExecutionPlanner: Sendable {
    public static func compile(
        _ config: CutscenePipelineConfig,
        memoryProfile: CutsceneMemoryProfile? = nil
    ) throws(BasaltError) -> CutsceneStageExecutionPlan {
        let valid = try config.validated()
        let resolvedProfile = memoryProfile
            ?? CutsceneGraphProfiles.profile(id: valid.hardwareProfileID)?.memoryProfile
            ?? .default64GB
        let graphSpec = try valid.toGraphSpec(memoryProfile: resolvedProfile)
        let timeline = try CutsceneGraphValidator.planTimeline(graphSpec)
        let masteringTiles = try CutsceneMasteringTilePlanner.plan(valid.toMasteringTileConfig())
        let nodes = buildOrderedDAG(valid, clearBetweenStages: resolvedProfile.strictPhasedTeardown)
        let plan = CutsceneStageExecutionPlan(
            sceneID: valid.sceneID,
            hardwareProfileID: valid.hardwareProfileID,
            stages: CutscenePipelineStage.allCases,
            nodes: nodes,
            timeline: timeline,
            masteringTiles: masteringTiles
        )
        guard plan.isTopologicallyOrdered() else {
            throw .invalidRequestStructure(details: "cutscene planner: compiled execution DAG is not topologically ordered")
        }
        return plan
    }

    public static func computeOceanMAEMLX(frames: MLXArray, roi: CutsceneNormalizedRect) throws(BasaltError) -> Double {
        guard frames.ndim == 4, frames.dim(0) >= 2, frames.dim(1) >= 1, frames.dim(2) >= 1, frames.dim(3) >= 1, frames.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE MLX: require floating-point 4D [T>=2, H>=1, W>=1, C>=1]")
        }
        let bounds = try OceanMAEGateEvaluator.pixelROI(width: frames.dim(2), height: frames.dim(1), roi: roi)
        let f32 = frames.asType(.float32)
        let allFinite = MLX.all(MLX.isFinite(f32))
        let maeArray = MLX.abs(f32[1..., bounds.y, bounds.x, 0...] - f32[..<(frames.dim(0) - 1), bounds.y, bounds.x, 0...]).mean()
        MLX.eval(allFinite, maeArray)
        guard allFinite.item(Bool.self) else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE MLX: frames contain NaN or infinity")
        }
        let mae = Double(maeArray.item(Float.self))
        guard mae.isFinite, mae >= 0.0 else {
            throw .invalidRequestStructure(details: "cutscene ocean_MAE MLX: computed non-finite MAE")
        }
        return mae
    }

    public static func evaluateOceanMAEMLX(
        frames: MLXArray,
        config: OceanMAEGateConfig,
        baseSeed: UInt64,
        attempt: Int
    ) throws(BasaltError) -> OceanMAEGateDecision {
        let evaluator = try OceanMAEGateEvaluator(config: config)
        let mae = try computeOceanMAEMLX(frames: frames, roi: config.waterROI)
        return try evaluator.evaluate(mae: mae, baseSeed: baseSeed, attempt: attempt)
    }

    public static func executeSyntheticPipeline(
        _ config: CutscenePipelineConfig,
        options: CutsceneSyntheticExecutionOptions = CutsceneSyntheticExecutionOptions()
    ) throws(BasaltError) -> CutsceneDryRunExecutionReport {
        try validateSyntheticOptions(options)
        let plan = try compile(config, memoryProfile: options.memoryProfile)
        let clearCache = options.memoryProfile?.strictPhasedTeardown
            ?? CutsceneGraphProfiles.profile(id: config.hardwareProfileID)?.memoryProfile.strictPhasedTeardown
            ?? true
        let dims = options.syntheticDimensions
        let stage1Photo = makeBasePhotoTensor(width: dims.width, height: dims.height, seed: config.stage1.baseSeed)
        let stage2Master = try runSyntheticStage2(base: stage1Photo, config: config.stage2, width: dims.width, height: dims.height)
        let keyframes = makeWeatherKeyframes(master: stage2Master, states: config.stage3.states)
        let bundle = try runSyntheticSegmentsAndMastering(config: config, keyframes: keyframes, options: options, clearCache: clearCache)
        return try finalizeDryRunReport(plan: plan, config: config, bundle: bundle, outputDirectoryURL: options.outputDirectoryURL)
    }
}

private extension CutsceneGraphExecutionPlanner {
    static func buildOrderedDAG(_ config: CutscenePipelineConfig, clearBetweenStages: Bool) -> [CutsceneDAGNode] {
        var nodes: [CutsceneDAGNode] = []
        let keyframeIDs = appendImageStageNodes(config, clearBetween: clearBetweenStages, into: &nodes)
        appendVideoAndMasteringNodes(config, keyframeIDs: keyframeIDs, clearBetween: clearBetweenStages, into: &nodes)
        return nodes
    }

    static func appendImageStageNodes(
        _ config: CutscenePipelineConfig,
        clearBetween: Bool,
        into nodes: inout [CutsceneDAGNode]
    ) -> [CutsceneWeatherState: String] {
        let stage1ID = "stage1_base_photo"
        let stage2ID = "stage2_logo_overlay_inpaint"
        nodes.append(CutsceneDAGNode(id: stage1ID, stage: .stage1Master, dependencies: [], modelRef: config.stage1.modelID, outputArtifact: "master.png", clearsCacheAfter: clearBetween))
        nodes.append(CutsceneDAGNode(id: stage2ID, stage: .stage2OverlayInpaint, dependencies: [stage1ID], modelRef: config.stage2.inpaintModelID, outputArtifact: "master_overlay.png", clearsCacheAfter: clearBetween))
        let parent = config.stage2.enabled ? stage2ID : stage1ID
        var keyframeIDs: [CutsceneWeatherState: String] = [:]
        for (idx, state) in config.stage3.states.enumerated() {
            let nodeID = "stage3_keyframe_\(state.rawValue)"
            keyframeIDs[state] = nodeID
            nodes.append(CutsceneDAGNode(id: nodeID, stage: .stage3Keyframes, dependencies: [parent], modelRef: config.stage3.modelID, outputArtifact: state.keyframeFileName, clearsCacheAfter: clearBetween && idx == config.stage3.states.count - 1))
        }
        return keyframeIDs
    }

    static func appendVideoAndMasteringNodes(
        _ config: CutscenePipelineConfig,
        keyframeIDs: [CutsceneWeatherState: String],
        clearBetween: Bool,
        into nodes: inout [CutsceneDAGNode]
    ) {
        var segmentIDs: [String] = []
        let videoRef = "\(config.stage4.models.highNoiseModelID)+\(config.stage4.models.lowNoiseModelID)"
        for (idx, seg) in config.stage4.segments.enumerated() {
            let nodeID = "stage4_segment_\(seg.id)"
            segmentIDs.append(nodeID)
            var deps: [String] = []
            if let fromDep = keyframeIDs[seg.from] { deps.append(fromDep) }
            if seg.to != seg.from, let toDep = keyframeIDs[seg.to] { deps.append(toDep) }
            nodes.append(CutsceneDAGNode(id: nodeID, stage: .stage4Segments, dependencies: deps, modelRef: videoRef, outputArtifact: "\(seg.id)_raw.mp4", clearsCacheAfter: clearBetween && idx == config.stage4.segments.count - 1))
        }
        var masteredIDs: [String] = []
        for (idx, seg) in config.stage4.segments.enumerated() {
            let nodeID = "stage5_master_\(seg.id)"
            masteredIDs.append(nodeID)
            nodes.append(CutsceneDAGNode(id: nodeID, stage: .stage5Mastering, dependencies: [segmentIDs[idx]], modelRef: config.stage5.tiles.upscalerModelID, outputArtifact: "\(seg.id).mp4", clearsCacheAfter: false))
        }
        nodes.append(CutsceneDAGNode(id: "stage5_lossless_concat_manifest", stage: .stage5Mastering, dependencies: masteredIDs, modelRef: config.stage5.postAndCodec.codec, outputArtifact: config.stage5.manifestFileName, clearsCacheAfter: clearBetween))
    }

    static func validateSyntheticOptions(_ options: CutsceneSyntheticExecutionOptions) throws(BasaltError) {
        let dims = options.syntheticDimensions
        guard dims.width >= 16, dims.height >= 16, dims.width <= 256, dims.height <= 256,
              dims.width.isMultiple(of: 16), dims.height.isMultiple(of: 16),
              (3 ... 33).contains(options.syntheticRawFrames), (options.syntheticRawFrames - 1).isMultiple(of: 2) else {
            throw .invalidRequestStructure(details: "cutscene dry-run: invalid syntheticDimensions or syntheticRawFrames")
        }
    }
}

private extension CutsceneGraphExecutionPlanner {
    static func makeBasePhotoTensor(width: Int, height: Int, seed: UInt64) -> MLXArray {
        var pixels = [Float](repeating: 0.0, count: height * width * 3)
        let phase = Float(seed % 29) * 0.002
        for y in 0 ..< height {
            let v = Float(y) / Float(max(1, height - 1))
            for x in 0 ..< width {
                let u = Float(x) / Float(max(1, width - 1))
                let idx = (y * width + x) * 3
                pixels[idx] = min(0.75, max(0.25, 0.35 + 0.25 * u + phase))
                pixels[idx + 1] = min(0.75, max(0.25, 0.32 + 0.25 * v))
                pixels[idx + 2] = min(0.75, max(0.25, 0.42 + 0.18 * (1.0 - u)))
            }
        }
        return MLXArray(pixels, [height, width, 3])
    }

    static func runSyntheticStage2(base: MLXArray, config: CutscenePipelineConfig.Stage2LogoOverlay, width: Int, height: Int) throws(BasaltError) -> MLXArray {
        guard config.enabled else { return base }
        let logoSize = max(4, min(width, height) / 2)
        let overlay = MLXArray([Float](repeating: 0.82, count: logoSize * logoSize * 3), [logoSize, logoSize, 3])
        let alpha = MLXArray([Float](repeating: 0.9, count: logoSize * logoSize), [logoSize, logoSize])
        let rect = NormalizedSurfaceRect(x: Float(config.targetRect.x), y: Float(config.targetRect.y), w: Float(config.targetRect.width), h: Float(config.targetRect.height))
        let warpSpec = SurfaceWarpSpec(targetRect: rect, parabolaCurvature: 0.06, opacity: 0.85, featherPixels: 1)
        let warped = try SurfaceOverlayWarpMetal.applyMultiplyWarp(base: base, overlay: overlay, alpha: alpha, spec: warpSpec)
        let inpainted = MLX.clip(warped.composited + warped.inpaintMask * (Float(0.03) * Float(config.denoise)), min: Float(0.20), max: Float(0.80))
        MLX.eval(inpainted)
        return inpainted
    }

    static func makeWeatherKeyframes(master: MLXArray, states: [CutsceneWeatherState]) -> [CutsceneWeatherState: MLXArray] {
        var result: [CutsceneWeatherState: MLXArray] = [:]
        for state in states {
            let tint: [Float] = switch state {
            case .sunny: [0.02, 0.01, 0.0]
            case .golden: [0.03, 0.015, -0.02]
            case .night: [-0.03, -0.02, 0.02]
            case .storm: [-0.02, -0.015, 0.015]
            }
            let kf = MLX.clip(master + MLXArray(tint, [1, 1, 3]), min: Float(0.20), max: Float(0.80))
            MLX.eval(kf)
            result[state] = kf
        }
        return result
    }

    static func synthesizeRawClip(
        startKF: MLXArray,
        endKF: MLXArray,
        rawFrames: Int,
        gate: OceanMAEGateConfig,
        seed: UInt64,
        frozenStatic: Bool
    ) throws(BasaltError) -> MLXArray {
        if frozenStatic { return MLX.stacked([MLXArray](repeating: startKF, count: rawFrames), axis: 0) }
        let (height, width) = (startKF.dim(0), startKF.dim(1))
        let bounds = try OceanMAEGateEvaluator.pixelROI(width: width, height: height, roi: gate.waterROI)
        var roiMask = [Float](repeating: 0.0, count: height * width)
        for y in bounds.y { for x in bounds.x { roiMask[y * width + x] = 1.0 } }
        let maskTensor = MLXArray(roiMask, [height, width, 1])
        let targetMAE = Float(0.5 * (gate.minMAE + gate.maxMAE))
        let seedBias = Float(seed % 53) * 0.0004
        var frames: [MLXArray] = []
        frames.reserveCapacity(rawFrames)
        let denom = Float(max(1, rawFrames - 1))
        for idx in 0 ..< rawFrames {
            let alpha = Float(idx) / denom
            let blended = startKF * (Float(1.0) - alpha) + endKF * alpha + seedBias
            let sign: Float = idx.isMultiple(of: 2) ? -0.5 : 0.5
            frames.append(MLX.clip(blended + maskTensor * (sign * targetMAE), min: Float(0.02), max: Float(0.98)))
        }
        let clip = MLX.stacked(frames, axis: 0)
        MLX.eval(clip)
        return clip
    }

    static func interpolateSyntheticClip(
        _ rawClip: MLXArray, segment: CutsceneSegmentSpec, stormCrossfadeFrames: Int
    ) throws(BasaltError) -> MLXArray {
        let interpConfig = CutsceneInterpolationConfig(factor: 2, ensembleSymmetric: false, dropTrailingEndpoint: true, flowSearchRadius: 0)
        var emitted: MLXArray
        switch segment.interpolationFactor {
        case 1: emitted = rawClip[0 ..< (rawClip.dim(0) - 1)]
        case 2: emitted = try CutsceneFrameInterpolator.interpolate2x(rawClip, config: interpConfig)
        case 4:
            let mid = try CutsceneFrameInterpolator.interpolate2x(rawClip, config: CutsceneInterpolationConfig(factor: 2, ensembleSymmetric: false, dropTrailingEndpoint: false, flowSearchRadius: 0))
            emitted = try CutsceneFrameInterpolator.interpolate2x(mid, config: interpConfig)
        default: throw .invalidRequestStructure(details: "cutscene dry-run: unsupported interpolationFactor \(segment.interpolationFactor)")
        }
        if segment.isStormCrossfadeVariant {
            let overlap = min(stormCrossfadeFrames, emitted.dim(0) / 2)
            emitted = try CutsceneFrameInterpolator.closeTimedI2VLoop(emitted, overlapFrames: overlap)
        } else if segment.mode == .i2vCrossfade, emitted.dim(0) >= 4 {
            emitted = try CutsceneFrameInterpolator.closeTimedI2VLoop(emitted, overlapFrames: max(1, min(2, emitted.dim(0) / 4)))
        }
        MLX.eval(emitted)
        return emitted
    }
}

private extension CutsceneGraphExecutionPlanner {
    static func runSyntheticSegmentsAndMastering(
        config: CutscenePipelineConfig,
        keyframes: [CutsceneWeatherState: MLXArray],
        options: CutsceneSyntheticExecutionOptions,
        clearCache: Bool
    ) throws(BasaltError) -> DryRunSegmentBundle {
        let evaluator = try OceanMAEGateEvaluator(config: config.stage4.oceanMAEGate)
        var results: [CutsceneDryRunSegmentResult] = []
        var inputs: [CutsceneManifestSegmentInput] = []
        results.reserveCapacity(config.stage4.segments.count)
        inputs.reserveCapacity(config.stage4.segments.count)
        var totalRetries = 0
        for segment in config.stage4.segments {
            guard let startKF = keyframes[segment.from], let endKF = keyframes[segment.to] else {
                throw .invalidRequestStructure(details: "cutscene dry-run: missing keyframe for '\(segment.id)'")
            }
            let accepted = try runSegmentWithMotionGate(segment: segment, startKF: startKF, endKF: endKF, config: config, evaluator: evaluator, options: options)
            totalRetries += accepted.retriesUsed
            let digest = try masterAndDigestSegment(frames: accepted.frames, segment: segment, config: config, seed: accepted.finalSeed)
            let emittedCount = accepted.frames.dim(0)
            results.append(CutsceneDryRunSegmentResult(segment: segment, emittedFrames: emittedCount, oceanMAE: accepted.oceanMAE, retriesUsed: accepted.retriesUsed, finalSeed: accepted.finalSeed, digestSHA256: digest))
            let metrics = CutsceneSegmentQualityMetrics(nativeMotionMAE: accepted.oceanMAE, seamErrorL1: 0.002, retryCount: accepted.retriesUsed, finalSeed: accepted.finalSeed, segmentSHA256: digest)
            inputs.append(CutsceneManifestSegmentInput(edgeID: segment.id, from: segment.from.rawValue, to: segment.to.rawValue, mode: segment.mode, frameCount: emittedCount, metrics: metrics))
        }
        return DryRunSegmentBundle(segmentResults: results, manifestInputs: inputs, totalRetries: totalRetries, clearCache: clearCache)
    }

    static func runSegmentWithMotionGate(
        segment: CutsceneSegmentSpec,
        startKF: MLXArray,
        endKF: MLXArray,
        config: CutscenePipelineConfig,
        evaluator: OceanMAEGateEvaluator,
        options: CutsceneSyntheticExecutionOptions
    ) throws(BasaltError) -> (frames: MLXArray, oceanMAE: Double, retriesUsed: Int, finalSeed: UInt64) {
        let gate = config.stage4.oceanMAEGate
        let forcedStatic = options.forcedStaticAttemptsBySegmentID[segment.id] ?? 0
        for attempt in 0 ... gate.maxRetries {
            let seed = try evaluator.seedForAttempt(attempt, baseSeed: segment.baseSeed)
            let rawClip = try synthesizeRawClip(startKF: startKF, endKF: endKF, rawFrames: options.syntheticRawFrames, gate: gate, seed: seed, frozenStatic: attempt < forcedStatic)
            let decision = try evaluateOceanMAEMLX(frames: rawClip, config: gate, baseSeed: segment.baseSeed, attempt: attempt)
            switch decision {
            case .accept(let mae, let acceptedAttempt, let acceptedSeed):
                let interpolated = try interpolateSyntheticClip(
                    rawClip, segment: segment, stormCrossfadeFrames: config.stage4.stormCrossfadeFrames
                )
                return (interpolated, mae, acceptedAttempt, acceptedSeed)
            case .retry:
                continue
            case .rejectExhausted(let mae, let kind, let attemptsUsed, _):
                throw .modelInferenceError(details: "cutscene ocean_MAE gate exhausted for '\(segment.id)' after \(attemptsUsed) attempts (mae=\(mae), class=\(kind.rawValue))")
            }
        }
        throw .modelInferenceError(details: "cutscene ocean_MAE gate exhausted for '\(segment.id)'")
    }

    static func masterAndDigestSegment(frames: MLXArray, segment: CutsceneSegmentSpec, config: CutscenePipelineConfig, seed: UInt64) throws(BasaltError) -> String {
        let upscaler = CutsceneBilinearTileUpscaler()
        let (h, w, scale) = (frames.dim(1), frames.dim(2), config.stage5.tiles.upscaleFactor)
        let (tileRows, tileCols) = (min(config.stage5.tiles.tileRows, h), min(config.stage5.tiles.tileCols, w))
        let overlap = min(config.stage5.tiles.inputOverlapPixels, max(0, min(h, w) / max(2, 2 * max(tileRows, tileCols))))
        let tilePlan = TileGridPlan(tileRows: tileRows, tileCols: tileCols, overlap: overlap, scaleFactor: scale)
        let targetH = min(h * scale, max(2, ((h * config.stage5.outputDimensions.height) / config.stage4.format.height) & ~1))
        let targetW = min(w * scale, max(2, ((w * config.stage5.outputDimensions.width) / config.stage4.format.width) & ~1))
        let upscaled0 = try CutsceneMasteringKernels.tiledUpscale(frames[0], plan: tilePlan) { tile throws(BasaltError) in
            try upscaler.upscaleTile(tile, scaleFactor: scale)
        }
        let down0 = try CutsceneMasteringKernels.areaDownsample(upscaled0, targetHeight: targetH, targetWidth: targetW)
        let denoised = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(frames, lumaSpatial: Float(config.stage5.postAndCodec.temporalDenoiseStrength) * 0.5, lumaTemporal: Float(config.stage5.postAndCodec.temporalDenoiseStrength))
        let grained = try CutsceneMasteringKernels.applyFilmGrain35mm(denoised, strength: Float(config.stage5.postAndCodec.filmGrainStrength), seed: seed)
        let (downMean, grainMean) = (down0.mean(), grained.mean())
        MLX.eval(downMean, grainMean)
        let downStr = String(format: "%.6f", Double(downMean.item(Float.self)))
        let grainStr = String(format: "%.6f", Double(grainMean.item(Float.self)))
        let payload = "\(segment.id):\(seed):\(down0.shape):\(grained.shape):\(downStr):\(grainStr)"
        return CutsceneSceneManifestBuilder.sha256Hex(of: Data(payload.utf8))
    }

    static func finalizeDryRunReport(
        plan: CutsceneStageExecutionPlan,
        config: CutscenePipelineConfig,
        bundle: DryRunSegmentBundle,
        outputDirectoryURL: URL?
    ) throws(BasaltError) -> CutsceneDryRunExecutionReport {
        let requiredExtra = config.stage4.segments.contains { $0.id == CutsceneSegmentSpec.stormCrossfadeSegmentID } ? [CutsceneSegmentSpec.stormCrossfadeSegmentID] : []
        let manifestReq = CutsceneSceneManifestBuildRequest(sceneID: config.sceneID, states: config.stage3.states.map(\.rawValue), segments: bundle.manifestInputs, timebase: config.stage4.format.fps, gopSize: config.stage5.postAndCodec.gopSize, requiredExtraSegmentIDs: requiredExtra)
        let manifest = try CutsceneSceneManifestBuilder.build(manifestReq)
        let document = try CutsceneSceneGraphDocument.build(hardwareProfileID: config.hardwareProfileID, codecProfile: config.codecProfileMetadata(), manifest: manifest, requiredExtraSegmentIDs: requiredExtra)
        let sceneJSON = try document.encodeCanonicalJSON(requiredExtraSegmentIDs: requiredExtra)
        let writtenURL: URL?
        if let dir = outputDirectoryURL {
            writtenURL = try CutsceneSafeArtifactLayout.writeContainedAtomic(sceneJSON, named: config.stage5.manifestFileName, in: dir)
        } else {
            writtenURL = nil
        }
        if bundle.clearCache { Memory.clearCache() }
        let stageRecords = [
            CutsceneDryRunStageRecord(stage: .stage1Master, nodeCount: plan.nodes(in: .stage1Master).count, itemsProduced: 1, cacheCleared: bundle.clearCache),
            CutsceneDryRunStageRecord(stage: .stage2OverlayInpaint, nodeCount: plan.nodes(in: .stage2OverlayInpaint).count, itemsProduced: config.stage2.enabled ? 1 : 0, cacheCleared: bundle.clearCache),
            CutsceneDryRunStageRecord(stage: .stage3Keyframes, nodeCount: plan.nodes(in: .stage3Keyframes).count, itemsProduced: config.stage3.states.count, cacheCleared: bundle.clearCache),
            CutsceneDryRunStageRecord(stage: .stage4Segments, nodeCount: plan.nodes(in: .stage4Segments).count, itemsProduced: bundle.segmentResults.count, totalRetries: bundle.totalRetries, cacheCleared: bundle.clearCache),
            CutsceneDryRunStageRecord(stage: .stage5Mastering, nodeCount: plan.nodes(in: .stage5Mastering).count, itemsProduced: bundle.segmentResults.count + 1, cacheCleared: bundle.clearCache),
        ]
        return CutsceneDryRunExecutionReport(plan: plan, stageRecords: stageRecords, segmentResults: bundle.segmentResults, document: document, sceneJSON: sceneJSON, sceneJSONURL: writtenURL)
    }
}
