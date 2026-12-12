import BasaltCore
import Foundation
import MLX
import MLXNN

struct LTX25RunContext {
    let directory: URL
    let request: VideoGenerationRequest
    let plan: VideoExecutionPlan
    let expectedEpoch: Int
    let continuation: AsyncThrowingStream<VideoGenerationEvent, any Error>.Continuation
}

struct LTX25LatentBatch {
    let grid: MLXArray
    let frames: Int
    let height: Int
    let width: Int
}

struct LTX25Phase1Conditioning {
    let video: MLXArray
    let audio: MLXArray
    let negativeVideo: MLXArray?
    let negativeAudio: MLXArray?
}

struct LTX25RawHiddenBatch {
    let positive: MLXArray
    let negative: MLXArray?
    let tokenCount: Int
    let aggregateProjection: LTX25AggregateProjectionOnly?
}

struct LTX25DenoiseStepInput {
    let videoLatents: MLXArray
    let audioLatents: MLXArray
    let cond: LTX25Phase1Conditioning
    let timestep: Float
    let frames: Int
    let height: Int
    let width: Int
    let guidance: Float
}

extension PhasedVideoRunnerActor {
    func runRealLTX25Pipeline(
        directory: URL,
        request: VideoGenerationRequest,
        plan: VideoExecutionPlan,
        expectedEpoch: Int,
        continuation: AsyncThrowingStream<VideoGenerationEvent, any Error>.Continuation
    ) async throws -> VideoGenerationResult {
        let started = ContinuousClock.now
        let ctx = LTX25RunContext(
            directory: directory,
            request: request,
            plan: plan,
            expectedEpoch: expectedEpoch,
            continuation: continuation
        )
        let realCfg = try LTX25RealConfig.load(from: directory)
        let cond = try await runRealLTX25Phase1(ctx: ctx, realCfg: realCfg)
        let latents = try await runRealLTX25Phase2(ctx: ctx, realCfg: realCfg, cond: cond)
        let muxed = try await runRealLTX25Phase3(ctx: ctx, latents: latents)
        let elapsed = started.duration(to: .now)
        let elapsedMs = max(1, Int(elapsed.components.seconds * 1_000 + elapsed.components.attoseconds / 1_000_000_000_000_000))
        var result = VideoGenerationResult(
            videoData: muxed,
            request: request,
            seed: Self.resolveSeed(request),
            executionMode: plan.mode
        )
        result.stepsExecuted = request.steps
        result.teacacheSkippedSteps = 0
        result.model = modelIdentifier
        result.elapsedMs = elapsedMs
        return result
    }

    private func runRealLTX25Phase1(
        ctx: LTX25RunContext,
        realCfg: LTX25RealConfig
    ) async throws -> LTX25Phase1Conditioning {
        await recordEvent(.loaded(.textConditioning))
        defer {
            await withTaskCancellationShield {
                await self.recordEvent(.unloaded(.textConditioning))
                if ctx.plan.clearCacheBetweenPhases {
                    Memory.clearCache()
                    await self.recordEvent(.cacheCleared(after: .textConditioning))
                }
            }
        }
        try Task.checkCancellation()
        try checkEpoch(ctx.expectedEpoch)
        let condPlan = LTX25ConditioningLocator.discover(in: ctx.directory)
        if condPlan.connectorsDirectory != nil && condPlan.textEncoder == nil {
            throw BasaltError.modelConfigurationInvalid(
                path: ctx.directory.path,
                reason: "ltx_2_5: connectors/ present but no Gemma 4 text_encoder found"
            )
        }
        guard let textSource = condPlan.textEncoder else {
            let videoCtx = MLXArray.zeros([1, 8, realCfg.crossAttentionDim], dtype: .float32)
            let audioCtx = MLXArray.zeros([1, 8, realCfg.audioCrossAttentionDim], dtype: .float32)
            eval(videoCtx, audioCtx)
            ctx.continuation.yield(.progress(VideoGenerationProgress(
                phase: .textConditioning,
                step: 1,
                totalSteps: 1,
                message: "LTX-2.5 pack has no bundled text_encoder/connectors; using null prompt conditioning on real DiT+VAE"
            )))
            await recordEvent(.completed(.textConditioning))
            return LTX25Phase1Conditioning(video: videoCtx, audio: audioCtx, negativeVideo: nil, negativeAudio: nil)
        }
        let batch = try await encodeRealLTX25Gemma4(source: textSource, condPlan: condPlan, ctx: ctx)
        try Task.checkCancellation()
        try checkEpoch(ctx.expectedEpoch)
        let (result, note) = try projectRealLTX25HiddenBatch(
            batch: batch,
            condPlan: condPlan,
            realCfg: realCfg,
            directory: ctx.directory
        )
        ctx.continuation.yield(.progress(VideoGenerationProgress(
            phase: .textConditioning, step: 1, totalSteps: 1, message: note
        )))
        await recordEvent(.completed(.textConditioning))
        return result
    }
}

extension PhasedVideoRunnerActor {
    fileprivate func encodeRealLTX25Gemma4(
        source: LTX25TextEncoderSource,
        condPlan: LTX25ConditioningPlan,
        ctx: LTX25RunContext
    ) async throws -> LTX25RawHiddenBatch {
        defer { Memory.clearCache() }
        let encoder = try LTX25Gemma4TextEncoderLoader.load(from: source)
        let posIDs = await LTX25Gemma4TextEncoderLoader.tokenizePrompt(
            ctx.request.prompt,
            tokenizerDir: condPlan.tokenizerDirectory,
            metadata: encoder.metadata
        )
        try Task.checkCancellation()
        try checkEpoch(ctx.expectedEpoch)
        let posStates = encoder.extractAllHiddenStates(tokenIDs: posIDs)
        var negStates: MLXArray?
        if ctx.request.config.guidanceScale > 1.0 {
            let negIDs = await LTX25Gemma4TextEncoderLoader.tokenizePrompt(
                ctx.request.negativePrompt ?? "",
                tokenizerDir: condPlan.tokenizerDirectory,
                metadata: encoder.metadata
            )
            try Task.checkCancellation()
            try checkEpoch(ctx.expectedEpoch)
            negStates = encoder.extractAllHiddenStates(tokenIDs: negIDs)
        }
        return LTX25RawHiddenBatch(
            positive: posStates,
            negative: negStates,
            tokenCount: posIDs.count,
            aggregateProjection: encoder.aggregateProjection
        )
    }

    fileprivate func projectRealLTX25HiddenBatch(
        batch: LTX25RawHiddenBatch,
        condPlan: LTX25ConditioningPlan,
        realCfg: LTX25RealConfig,
        directory: URL
    ) throws(BasaltError) -> (LTX25Phase1Conditioning, String) {
        if let connDir = condPlan.connectorsDirectory {
            defer { Memory.clearCache() }
            let connRoot = LTX25PathValidator.isContainedDirectory(connDir, under: directory) ? directory : connDir
            let connectors = try LTX25TextConnectorsLoader.load(from: connDir, root: connRoot)
            let multiple = connectors.config.requiredSequenceMultiple
            let cond = try mapPositiveAndNegative(batch) { states throws(BasaltError) in
                let (padded, mask) = LTX25Gemma4TextEncoder.padHiddenStatesToMultiple(states, multiple: multiple)
                let (v, a, _) = try connectors(padded, attentionMask: mask)
                return (v, a)
            }
            return (cond, "Encoded LTX-2.5 real Gemma 4 + LTX2TextConnectors conditioning (\(batch.tokenCount) tokens)")
        }
        if let agg = batch.aggregateProjection {
            let cond = try mapPositiveAndNegative(batch) { states throws(BasaltError) in
                let mask = MLXArray.ones([states.dim(0), states.dim(1)], dtype: .int32)
                return agg.project(states, attentionMask: mask)
            }
            return (cond, "Encoded LTX-2.5 Gemma 4 + aggregate_embed conditioning (\(batch.tokenCount) tokens)")
        }
        let cond = try mapPositiveAndNegative(batch) { states in
            LTX25Gemma4TextEncoder.adaptHiddenStatesWithoutConnectors(
                states,
                videoDim: realCfg.crossAttentionDim,
                audioDim: realCfg.audioCrossAttentionDim
            )
        }
        return (cond, "Encoded LTX-2.5 Gemma 4 conditioning without connectors/ weights (\(batch.tokenCount) tokens; RMS adapter)")
    }

    private func mapPositiveAndNegative(
        _ batch: LTX25RawHiddenBatch,
        transform: (MLXArray) throws(BasaltError) -> (video: MLXArray, audio: MLXArray)
    ) throws(BasaltError) -> LTX25Phase1Conditioning {
        let pos = try transform(batch.positive)
        if let negStates = batch.negative {
            let neg = try transform(negStates)
            eval(pos.video, pos.audio, neg.video, neg.audio)
            return LTX25Phase1Conditioning(
                video: pos.video,
                audio: pos.audio,
                negativeVideo: neg.video,
                negativeAudio: neg.audio
            )
        }
        eval(pos.video, pos.audio)
        return LTX25Phase1Conditioning(video: pos.video, audio: pos.audio, negativeVideo: nil, negativeAudio: nil)
    }
}

extension PhasedVideoRunnerActor {
    fileprivate func runRealLTX25Phase2(
        ctx: LTX25RunContext,
        realCfg: LTX25RealConfig,
        cond: LTX25Phase1Conditioning
    ) async throws -> LTX25LatentBatch {
        await recordEvent(.loaded(.denoising))
        defer {
            await withTaskCancellationShield {
                await self.recordEvent(.unloaded(.denoising))
                Memory.clearCache()
                await self.recordEvent(.cacheCleared(after: .denoising))
            }
        }
        try Task.checkCancellation()
        try checkEpoch(ctx.expectedEpoch)
        let transformer = try LTX25RealLoader.loadTransformer(in: ctx.directory)
        let tScale = max(1, realCfg.vaeScaleFactors.first ?? 8)
        let sScale = max(1, realCfg.vaeScaleFactors.last ?? 32)
        let fLat = max(1, (max(0, ctx.request.frames - 1) / tScale) + 1)
        let hLat = max(1, ctx.request.height / sScale)
        let wLat = max(1, ctx.request.width / sScale)
        let keys = MLXRandom.split(key: MLXRandom.key(Self.resolveSeed(ctx.request)), into: 2)
        var vLat = MLXRandom.normal([1, fLat * hLat * wLat, realCfg.inChannels], dtype: .float32, key: keys[0])
        var aLat = MLXRandom.normal([1, max(1, fLat * 4), realCfg.audioInChannels], dtype: .float32, key: keys[1])
        let steps = max(1, ctx.request.steps)
        let sigmas = RectifiedFlowSchedule.fluxSigmas(
            steps: steps, imageSeqLen: fLat * hLat * wLat, baseShift: 0.95, maxShift: 2.05
        )
        let guidance = Float(ctx.request.config.guidanceScale)
        for step in 0 ..< steps {
            try Task.checkCancellation()
            try checkEpoch(ctx.expectedEpoch)
            let dt = sigmas[step + 1] - sigmas[step]
            let stepInput = LTX25DenoiseStepInput(
                videoLatents: vLat,
                audioLatents: aLat,
                cond: cond,
                timestep: sigmas[step],
                frames: fLat,
                height: hLat,
                width: wLat,
                guidance: guidance
            )
            let (vVel, aVel) = evaluateVelocityWithCFG(transformer: transformer, input: stepInput)
            vLat = vLat + dt * vVel
            aLat = aLat + dt * aVel
            eval(vLat, aLat)
            ctx.continuation.yield(.progress(VideoGenerationProgress(
                phase: .denoising, step: step + 1, totalSteps: steps,
                message: "LTX-2.5 real DiT step \(step + 1)/\(steps)"
            )))
            await Task.yield()
        }
        let grid = vLat.reshaped(1, fLat, hLat, wLat, realCfg.outChannels)
        eval(grid)
        await recordEvent(.completed(.denoising))
        return LTX25LatentBatch(grid: grid, frames: fLat, height: hLat, width: wLat)
    }

    private func evaluateVelocityWithCFG(
        transformer: LTX25RealTransformer,
        input: LTX25DenoiseStepInput
    ) -> (video: MLXArray, audio: MLXArray) {
        let grid = (frames: input.frames, height: input.height, width: input.width)
        let vel = transformer.predictVelocity(
            videoLatents: input.videoLatents,
            audioLatents: input.audioLatents,
            videoContext: input.cond.video,
            audioContext: input.cond.audio,
            timestep: input.timestep,
            grid: grid
        )
        guard input.guidance > 1.0, let negV = input.cond.negativeVideo, let negA = input.cond.negativeAudio else {
            return (vel.video.asType(.float32), vel.audio.asType(.float32))
        }
        let uncond = transformer.predictVelocity(
            videoLatents: input.videoLatents,
            audioLatents: input.audioLatents,
            videoContext: negV,
            audioContext: negA,
            timestep: input.timestep,
            grid: grid
        )
        let vPos = vel.video.asType(.float32)
        let aPos = vel.audio.asType(.float32)
        let vNeg = uncond.video.asType(.float32)
        let aNeg = uncond.audio.asType(.float32)
        return (vNeg + input.guidance * (vPos - vNeg), aNeg + input.guidance * (aPos - aNeg))
    }
}

extension PhasedVideoRunnerActor {
    fileprivate func runRealLTX25Phase3(
        ctx: LTX25RunContext,
        latents: LTX25LatentBatch
    ) async throws -> Data {
        await recordEvent(.loaded(.vaeAndAudioMuxing))
        defer {
            await withTaskCancellationShield {
                await self.recordEvent(.unloaded(.vaeAndAudioMuxing))
                Memory.clearCache()
                await self.recordEvent(.cacheCleared(after: .vaeAndAudioMuxing))
            }
        }
        try Task.checkCancellation()
        try checkEpoch(ctx.expectedEpoch)
        guard let vae = try LTX25RealVideoVAEDecoder.loadIfPresent(in: ctx.directory) else {
            throw BasaltError.weightsCorrupted(
                path: ctx.directory.path,
                reason: "ltx_2_5: missing vae/diffusion_pytorch_model.safetensors"
            )
        }
        let decoded = vae.decodeLatents(latents.grid)
        eval(decoded)
        let outFrames = try buildRealVideoBuffers(decoded: decoded, request: ctx.request)
        let audio: AVAudioTrackPayload? = if ctx.request.config.includeAudio {
            try Self.synthesizeSynchronizedAudio(request: ctx.request, envelope: [Float](repeating: 0.0, count: 32))
        } else {
            nil
        }
        ctx.continuation.yield(.progress(VideoGenerationProgress(
            phase: .vaeAndAudioMuxing, step: 1, totalSteps: 2,
            message: "Decoded \(outFrames.count) real LTX-2.5 VAE frames; muxing"
        )))
        let muxSpec = AVMuxingSpec(
            containerFormat: ctx.request.containerFormat,
            videoCodec: ctx.request.config.codec,
            audioCodec: ctx.request.config.audioCodec,
            dimensions: VideoDimensions(width: ctx.request.width, height: ctx.request.height),
            fps: ctx.request.fps
        )
        let muxed = try await AVAssetWriterMP4Muxer.muxToData(frames: outFrames, audio: audio, spec: muxSpec)
        try checkEpoch(ctx.expectedEpoch)
        ctx.continuation.yield(.progress(VideoGenerationProgress(
            phase: .vaeAndAudioMuxing, step: 2, totalSteps: 2,
            message: "Completed LTX-2.5 native AVAssetWriter muxing"
        )))
        await recordEvent(.completed(.vaeAndAudioMuxing))
        return muxed
    }

    private func buildRealVideoBuffers(
        decoded: MLXArray,
        request: VideoGenerationRequest
    ) throws(BasaltError) -> [AVVideoFrameBuffer] {
        let totalT = decoded.dim(1)
        let decH = decoded.dim(2)
        let decW = decoded.dim(3)
        var buffers: [AVVideoFrameBuffer] = []
        buffers.reserveCapacity(request.frames)
        for idx in 0 ..< request.frames {
            let tIdx = min(totalT - 1, idx)
            var frame = decoded[0, tIdx, 0..., 0..., 0...].asType(.float32)
            if decH != request.height || decW != request.width {
                frame = TinyAutoencoderPreview.upsampleBilinearGrid(
                    frame,
                    height: request.height,
                    width: request.width
                )
            }
            eval(frame)
            let floats = frame.asArray(Float.self)
            buffers.append(try AVVideoFrameBuffer.fromRGBFloats(floats.span, width: request.width, height: request.height))
        }
        return buffers
    }
}
