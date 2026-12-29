import BasaltCore
import Foundation
import MLX

private struct CutsceneEdgeRunContext {
    let target: CutsceneSegmentRequest.Target
    let thresholds: MotionGateThresholds
    let ensemble: Bool
    let radius: Int
}

extension CutscenePipelineOrchestrator {
    static func checkCancellation() throws(BasaltError) {
        if Task.isCancelled { throw .cancelled }
    }

    static func elapsedMs(since start: ContinuousClock.Instant) -> Int {
        let elapsed = ContinuousClock.now - start
        return max(1, Int(elapsed.components.seconds * 1_000 + elapsed.components.attoseconds / 1_000_000_000_000_000))
    }

    static func resolveOutputDirectory(_ raw: String, base: URL?) throws(BasaltError) -> URL {
        let candidate = raw.hasPrefix("/")
            ? URL(fileURLWithPath: raw)
            : (base ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)).appendingPathComponent(raw)
        return try CutsceneSafeArtifactLayout.ensureContainedOutputDirectory(candidate)
    }

    static func persistRGBPNG(_ image: CutsceneRGBImageBuffer, named fileName: String, in outDir: URL) throws(BasaltError) {
        let encoded = try ImagePNGCodec.encodePixels(
            image.rgbPixels, dimensions: ImageDimensions(width: image.width, height: image.height), channels: 3, format: .png
        )
        _ = try CutsceneSafeArtifactLayout.writeContainedAtomic(encoded.data, named: fileName, in: outDir)
    }

    func invokeProvider<T>(_ stage: String, _ work: () async throws -> T) async throws(BasaltError) -> T {
        do { return try await work() }
        catch is CancellationError { throw .cancelled }
        catch let error as BasaltError { throw error }
        catch { throw .modelInferenceError(details: "cutscene \(stage): \(error.localizedDescription)") }
    }

    func runStage1Master(_ context: CutsceneStreamContext) async throws(BasaltError) -> (CutsceneRGBImageBuffer, CutsceneStageTelemetry) {
        let started = ContinuousClock.now
        try Self.checkCancellation()
        let dims: ImageDimensions
        if let compose = context.compose {
            dims = try ImageGenerationRequest.parseSize(compose.master.size)
        } else {
            dims = ImageDimensions(width: context.graph.width, height: context.graph.height)
        }
        let req = CutsceneMasterRequest(
            sceneID: context.graph.sceneID, model: context.compose?.master.model ?? "master_t2i",
            vae: context.compose?.master.vae ?? "vae", dimensions: dims, steps: context.compose?.master.steps ?? 8
        )
        let image = try await invokeProvider("stage1_master") { try await providers.master.generateMaster(req) }
        guard image.width == dims.width, image.height == dims.height else {
            throw .invalidRequestStructure(details: "cutscene stage1: provider image dimensions do not match request")
        }
        try Self.persistRGBPNG(image, named: context.layout.masterFileName, in: context.outDir)
        let clear = context.graph.memoryProfile.strictPhasedTeardown
        if clear { Memory.clearCache() }
        return (image, CutsceneStageTelemetry(stage: .stage1Master, elapsedMs: Self.elapsedMs(since: started), itemsProcessed: 1, cacheCleared: clear))
    }

    func runStage2Overlay(
        master: CutsceneRGBImageBuffer,
        context: CutsceneStreamContext
    ) async throws(BasaltError) -> (CutsceneRGBImageBuffer, CutsceneStageTelemetry) {
        let started = ContinuousClock.now
        try Self.checkCancellation()
        guard context.compose?.overlay.enabled ?? (context.options.overlayInput != nil),
              let overlayInput = context.options.overlayInput else {
            return (master, CutsceneStageTelemetry(stage: .stage2OverlayInpaint, elapsedMs: Self.elapsedMs(since: started), itemsProcessed: 0))
        }
        let alphaTensor = try Self.makeAlphaTensor(overlayInput)
        let warped = try SurfaceOverlayWarpMetal.applyMultiplyWarp(
            base: master.toMLXArray(), overlay: overlayInput.overlay.toMLXArray(), alpha: alphaTensor, spec: overlayInput.warpSpec
        )
        let composited = try CutsceneRGBImageBuffer.fromMLXArray(warped.composited)
        let maskFlat = warped.inpaintMask.reshaped([-1]).asType(.float32).asArray(Float.self)
        let req = CutsceneInpaintRequest(
            sceneID: context.layout.sceneID, model: context.compose?.overlay.inpaintModel ?? "master_t2i",
            denoise: context.compose?.overlay.denoise ?? 0.28, composited: composited, maskValues: maskFlat
        )
        let inpainted = try await invokeProvider("stage2_overlay") { try await providers.master.inpaintOverlay(req) }
        guard inpainted.width == composited.width, inpainted.height == composited.height else {
            throw .invalidRequestStructure(details: "cutscene stage2: provider image dimensions do not match request")
        }
        try Self.persistRGBPNG(inpainted, named: context.layout.overlayFileName, in: context.outDir)
        let maskImg = try CutsceneRGBImageBuffer(width: composited.width, height: composited.height, rgbPixels: Self.grayscaleToRGB(maskFlat))
        try Self.persistRGBPNG(maskImg, named: context.layout.maskFileName, in: context.outDir)
        let clear = context.graph.memoryProfile.strictPhasedTeardown
        if clear { Memory.clearCache() }
        return (inpainted, CutsceneStageTelemetry(stage: .stage2OverlayInpaint, elapsedMs: Self.elapsedMs(since: started), itemsProcessed: 1, cacheCleared: clear))
    }

    func runStage3Keyframes(
        master: CutsceneRGBImageBuffer,
        context: CutsceneStreamContext
    ) async throws(BasaltError) -> ([String: CutsceneRGBImageBuffer], CutsceneStageTelemetry) {
        let started = ContinuousClock.now
        var bySafeKey: [String: CutsceneRGBImageBuffer] = [:]
        bySafeKey.reserveCapacity(context.layout.states.count)
        let model = context.compose?.keyframes.model ?? "reference_edit"
        let lock = context.compose?.keyframes.lockCameraAndMask ?? true
        for stateRef in context.layout.states {
            try Self.checkCancellation()
            let req = CutsceneKeyframeRequest(
                sceneID: context.graph.sceneID, model: model, state: stateRef, masterImage: master, lockCameraAndMask: lock
            )
            let frame = try await invokeProvider("stage3_keyframes[\(stateRef.safeKey)]") {
                try await providers.keyframe.generateKeyframe(req)
            }
            try Self.persistRGBPNG(frame, named: stateRef.fileName, in: context.outDir)
            bySafeKey[stateRef.safeKey] = frame
        }
        let clear = context.graph.memoryProfile.strictPhasedTeardown
        if clear { Memory.clearCache() }
        let telemetry = CutsceneStageTelemetry(
            stage: .stage3Keyframes, elapsedMs: Self.elapsedMs(since: started),
            itemsProcessed: context.layout.states.count, cacheCleared: clear
        )
        return (bySafeKey, telemetry)
    }

    private static func makeAlphaTensor(_ input: CutsceneOverlayInput) throws(BasaltError) -> MLXArray? {
        guard let alpha = input.alpha else { return nil }
        let expected = input.overlay.width * input.overlay.height
        guard alpha.count == expected else {
            throw .invalidRequestStructure(details: "cutscene stage2: alpha count \(alpha.count) != \(expected)")
        }
        return MLXArray(alpha, [input.overlay.height, input.overlay.width])
    }

    private static func grayscaleToRGB(_ mask: [Float]) -> [Float] {
        var rgb = [Float](repeating: 0, count: mask.count * 3)
        for idx in mask.indices {
            let v = mask[idx].isFinite ? min(1.0, max(0.0, mask[idx])) : 0.0
            (rgb[idx * 3], rgb[idx * 3 + 1], rgb[idx * 3 + 2]) = (v, v, v)
        }
        return rgb
    }
}

extension CutscenePipelineOrchestrator {
    func streamSegmentsAndMaster(
        keyframes: [String: CutsceneRGBImageBuffer],
        context: CutsceneStreamContext
    ) async throws(BasaltError) -> (SceneManifest, URL, URL?, CutsceneStageTelemetry, CutsceneStageTelemetry) {
        let tilePlan = try Self.tileGridPlan(for: context.graph.mastering)
        let runContext = Self.makeEdgeRunContext(context)
        let clear = context.graph.memoryProfile.strictPhasedTeardown
        var provenances: [CutsceneSegmentProvenance] = []
        provenances.reserveCapacity(context.graph.edges.count)
        var segmentURLs: [URL] = []
        segmentURLs.reserveCapacity(context.graph.edges.count)
        var stage4Ms = 0
        var stage5Ms = 0
        var totalRetries = 0
        for index in context.graph.edges.indices {
            try Self.checkCancellation()
            let artifact = context.layout.edges[index]
            guard let startKF = keyframes[artifact.startStateKey], let endKF = keyframes[artifact.endStateKey] else {
                throw .invalidRequestStructure(details: "cutscene stage4: missing keyframe for '\(context.graph.edges[index].id)'")
            }
            let s4Start = ContinuousClock.now
            let accepted = try await generateAndInterpolateEdge(
                runContext: runContext, edge: context.graph.edges[index],
                planned: context.plan.segments[index], artifact: artifact,
                startKeyframe: startKF, endKeyframe: endKF
            )
            stage4Ms += Self.elapsedMs(since: s4Start)
            totalRetries += accepted.retryCount
            let s5Start = ContinuousClock.now
            let (segURL, provenance) = try await streamMasterAndMuxSegment(
                accepted, mastering: context.graph.mastering, tilePlan: tilePlan, outDir: context.outDir, clearCache: clear
            )
            stage5Ms += Self.elapsedMs(since: s5Start)
            segmentURLs.append(segURL)
            provenances.append(provenance)
            if clear { Memory.clearCache() }
        }
        let (manifest, manifestURL, combinedURL, finalizeMs) = try await finalizeSceneOutputs(
            segmentURLs: segmentURLs, provenances: provenances, context: context
        )
        let s4 = CutsceneStageTelemetry(
            stage: .stage4Segments, elapsedMs: stage4Ms, itemsProcessed: provenances.count, retryCount: totalRetries, cacheCleared: clear
        )
        let s5 = CutsceneStageTelemetry(
            stage: .stage5Mastering, elapsedMs: stage5Ms + finalizeMs, itemsProcessed: provenances.count, cacheCleared: clear
        )
        return (manifest, manifestURL, combinedURL, s4, s5)
    }

    private func finalizeSceneOutputs(
        segmentURLs: [URL],
        provenances: [CutsceneSegmentProvenance],
        context: CutsceneStreamContext
    ) async throws(BasaltError) -> (SceneManifest, URL, URL?, Int) {
        let started = ContinuousClock.now
        let combinedURL: URL?
        if context.options.writeCombinedVideo {
            combinedURL = try await Self.remuxClosedSegments(
                segmentURLs: segmentURLs, plan: context.plan, mastering: context.graph.mastering,
                fileName: context.layout.combinedVideoFileName, in: context.outDir
            )
        } else {
            combinedURL = nil
        }
        let manifest = SceneManifest(
            sceneID: context.plan.sceneID, timebase: context.plan.timebase,
            totalFrames: context.plan.totalFrames, edges: provenances
        )
        let manifestURL = try withTaskCancellationShield { () throws(BasaltError) in
            try CutsceneSceneManifestStore.save(manifest, named: context.layout.manifestFileName, in: context.outDir, plan: context.plan)
        }
        if context.graph.memoryProfile.strictPhasedTeardown { Memory.clearCache() }
        return (manifest, manifestURL, combinedURL, Self.elapsedMs(since: started))
    }

    static func referenceEndFrame(edge: CutsceneSegmentEdge, endKeyframe: CutsceneRGBImageBuffer, canvas: VideoDimensions) throws(BasaltError) -> MLXArray? {
        if edge.startState == edge.endState { return nil }
        let tensor = endKeyframe.toMLXArray()
        if endKeyframe.width == canvas.width, endKeyframe.height == canvas.height { return tensor }
        if endKeyframe.width >= canvas.width, endKeyframe.height >= canvas.height {
            return try CutsceneMasteringKernels.areaDownsample(tensor, targetHeight: canvas.height, targetWidth: canvas.width)
        }
        let range = 1 ... VideoGenerationRequest.maxDimension
        guard range.contains(canvas.width), range.contains(canvas.height),
              endKeyframe.width <= ImageGenerationRequest.maxDimension,
              endKeyframe.height <= ImageGenerationRequest.maxDimension else {
            throw .invalidRequestStructure(details: "cutscene stage4: invalid transition reference dimensions")
        }
        return VisionImageResampler.resizeHWC(tensor, height: canvas.height, width: canvas.width, mode: .bilinear)
    }

    private static func makeEdgeRunContext(_ context: CutsceneStreamContext) -> CutsceneEdgeRunContext {
        let gate = context.graph.motionGate
        let thresholds = MotionGateThresholds(
            minMAE: Float(gate.minMAE), maxMAE: Float(gate.maxMAE),
            roi: NormalizedSurfaceRect(x: Float(gate.roi.x), y: Float(gate.roi.y), w: Float(gate.roi.width), h: Float(gate.roi.height)),
            maxRetries: gate.maxRetries, seedStride: gate.seedStride
        )
        let target = CutsceneSegmentRequest.Target(
            sceneID: context.graph.sceneID, model: context.compose?.segments.model ?? "video_flf2v",
            lora: context.compose?.segments.lora,
            canvas: VideoDimensions(width: context.graph.width, height: context.graph.height),
            steps: context.compose?.segments.steps ?? 8
        )
        return CutsceneEdgeRunContext(
            target: target, thresholds: thresholds,
            ensemble: context.compose?.segments.interpolate.ensemble ?? true,
            radius: context.options.flowSearchRadius
        )
    }
}

private extension CutscenePipelineOrchestrator {
    func generateAndInterpolateEdge(
        runContext: CutsceneEdgeRunContext, edge: CutsceneSegmentEdge, planned: CutscenePlannedSegment,
        artifact: CutsceneEdgeArtifactRef, startKeyframe: CutsceneRGBImageBuffer, endKeyframe: CutsceneRGBImageBuffer
    ) async throws(BasaltError) -> CutsceneAcceptedSegment {
        let refEnd = try Self.referenceEndFrame(edge: edge, endKeyframe: endKeyframe, canvas: runContext.target.canvas)
        for attemptIndex in 0 ..< planned.seedSchedule.count {
            try Self.checkCancellation()
            let seed = planned.seedSchedule[attemptIndex]
            let request = CutsceneSegmentRequest(
                target: runContext.target, edge: edge, artifact: artifact, startKeyframe: startKeyframe,
                endKeyframe: endKeyframe, attempt: CutsceneSegmentRequest.Attempt(seed: seed, index: attemptIndex)
            )
            let rawFrames = try await fetchValidatedSegmentFrames(request, expectedFrames: edge.rawFrameCount)
            let outcome = try CutsceneMotionGateMetal.evaluate(
                frames: rawFrames, referenceEndFrame: refEnd, thresholds: runContext.thresholds, baseSeed: edge.baseSeed, attempt: attemptIndex
            )
            switch outcome.decision {
            case .accept:
                let emitted = try Self.interpolateSegment(rawFrames, edge: edge, ensemble: runContext.ensemble, radius: runContext.radius)
                guard emitted.dim(0) == planned.emittedFrameCount else {
                    throw .modelInferenceError(details: "cutscene stage4: emitted count mismatch for '\(edge.id)'")
                }
                return CutsceneAcceptedSegment(
                    edge: edge, planned: planned, artifact: artifact, frames: emitted,
                    nativeMotionMAE: outcome.roiMotionMAE, seamErrorL1: outcome.seamErrorL1, retryCount: attemptIndex, finalSeed: seed
                )
            case .retry(let nextSeed):
                let expectedNext = attemptIndex + 1 < planned.seedSchedule.count ? planned.seedSchedule[attemptIndex + 1] : nextSeed
                guard nextSeed == expectedNext else {
                    throw .modelInferenceError(details: "cutscene stage4: retry seed divergence for '\(edge.id)'")
                }
            case .rejectExhausted:
                throw .modelInferenceError(details: "cutscene stage4: edge '\(edge.id)' failed motion gate after \(attemptIndex + 1) attempts")
            }
        }
        throw .modelInferenceError(details: "cutscene stage4: edge '\(edge.id)' exhausted deterministic seed schedule")
    }

    func fetchValidatedSegmentFrames(_ request: CutsceneSegmentRequest, expectedFrames: Int) async throws(BasaltError) -> MLXArray {
        let rawSeq = try await invokeProvider("stage4_segments[\(request.artifact.safeKey)]") {
            try await providers.segment.generateSegment(request)
        }
        guard rawSeq.frameCount == expectedFrames, rawSeq.width == request.width, rawSeq.height == request.height else {
            throw .invalidRequestStructure(details: "cutscene stage4: edge '\(request.edge.id)' shape mismatch")
        }
        return rawSeq.toMLXArray()
    }

    static func interpolateSegment(_ rawFrames: MLXArray, edge: CutsceneSegmentEdge, ensemble: Bool, radius: Int) throws(BasaltError) -> MLXArray {
        let dropTrail = edge.endpointRule == .halfOpenSharedEndpoint
        var result: MLXArray
        switch edge.interpolationFactor {
        case 1:
            result = dropTrail ? rawFrames[0 ..< (rawFrames.dim(0) - 1)] : rawFrames
        case 2:
            result = try CutsceneFrameInterpolator.interpolate2x(
                rawFrames, config: CutsceneInterpolationConfig(factor: 2, ensembleSymmetric: ensemble, dropTrailingEndpoint: dropTrail, flowSearchRadius: radius)
            )
        case 4:
            let mid = try CutsceneFrameInterpolator.interpolate2x(
                rawFrames, config: CutsceneInterpolationConfig(factor: 2, ensembleSymmetric: ensemble, dropTrailingEndpoint: false, flowSearchRadius: radius)
            )
            result = try CutsceneFrameInterpolator.interpolate2x(
                mid, config: CutsceneInterpolationConfig(factor: 2, ensembleSymmetric: ensemble, dropTrailingEndpoint: dropTrail, flowSearchRadius: radius)
            )
        default:
            throw .invalidRequestStructure(details: "cutscene stage4: unsupported interpolationFactor \(edge.interpolationFactor)")
        }
        if edge.mode == .i2vCrossfade, result.dim(0) >= 4 {
            let count = result.dim(0)
            let overlap = max(1, min(4, count / 4))
            result = try CutsceneFrameInterpolator.closeTimedI2VLoop(result, overlapFrames: overlap)
        }
        eval(result)
        return result
    }
}
