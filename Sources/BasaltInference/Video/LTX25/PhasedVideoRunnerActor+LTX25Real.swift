import BasaltCore
import Foundation
import MLX
import MLXNN

package struct LTX25SchedulerConfig: Sendable, Equatable {
    package static let distilledSigmaValues: [Float] = [
        1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875,
    ]

    package var isPresent: Bool = false
    package var useDynamicShifting: Bool = true
    package var baseImageSeqLen: Int = 1024
    package var maxImageSeqLen: Int = 4096
    package var baseShift: Float = 0.95
    package var maxShift: Float = 2.05
    package var shift: Float = 1.0
    package var shiftTerminal: Float?

    package var isDistilled: Bool {
        isPresent && !useDynamicShifting && shiftTerminal == nil && abs(shift - 1.0) < 1e-4
    }

    package static func load(from directory: URL) -> LTX25SchedulerConfig {
        let url = directory.appending(path: "scheduler/scheduler_config.json")
        guard LTX25PathValidator.isContainedRegularFile(url, under: directory),
              let data = try? Data(contentsOf: url.resolvingSymlinksInPath()),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            return LTX25SchedulerConfig()
        }
        return parse(json)
    }

    package static func parse(_ json: [String: Any]) -> LTX25SchedulerConfig {
        var c = LTX25SchedulerConfig()
        c.isPresent = true
        if let v = json["use_dynamic_shifting"] as? Bool { c.useDynamicShifting = v }
        if let v = (json["base_image_seq_len"] as? NSNumber)?.intValue { c.baseImageSeqLen = max(1, v) }
        if let v = (json["max_image_seq_len"] as? NSNumber)?.intValue { c.maxImageSeqLen = max(2, v) }
        if let v = (json["base_shift"] as? NSNumber)?.floatValue { c.baseShift = v }
        if let v = (json["max_shift"] as? NSNumber)?.floatValue { c.maxShift = v }
        if let v = (json["shift"] as? NSNumber)?.floatValue, v > 0 { c.shift = v }
        if let raw = json["shift_terminal"], !(raw is NSNull), let n = raw as? NSNumber {
            c.shiftTerminal = n.floatValue
        }
        return c
    }

    package func buildSigmas(steps: Int, imageSeqLen: Int) -> [Float] {
        let count = max(1, steps)
        if isDistilled {
            return Self.resampleDistilledSigmas(steps: count)
        }
        var sigmas = (0 ..< count).map { idx -> Float in
            let linear = Float(count - idx) / Float(count)
            if useDynamicShifting {
                let mu = RectifiedFlowSchedule.fluxMu(
                    imageSeqLen: imageSeqLen,
                    baseSeqLen: baseImageSeqLen,
                    maxSeqLen: maxImageSeqLen,
                    baseShift: baseShift,
                    maxShift: maxShift
                )
                return Self.exponentialShift(t: linear, mu: mu)
            }
            let denom = 1.0 + (shift - 1.0) * linear
            return denom > 0 ? (shift * linear) / denom : linear
        }
        if let terminal = shiftTerminal, terminal > 0, terminal < 1, let last = sigmas.last {
            let oneMinus = sigmas.map { 1.0 - $0 }
            let scale = (1.0 - last) / (1.0 - terminal)
            if scale > 0 {
                sigmas = oneMinus.map { 1.0 - ($0 / scale) }
            }
        }
        sigmas.append(0.0)
        return sigmas
    }

    private static func resampleDistilledSigmas(steps: Int) -> [Float] {
        let base = distilledSigmaValues
        if steps == base.count {
            return base + [0.0]
        }
        let curve = base + [0.0]
        var out: [Float] = []
        out.reserveCapacity(steps + 1)
        let maxIdx = Float(curve.count - 1)
        for i in 0 ..< steps {
            let pos = (Float(i) / Float(steps)) * maxIdx
            let lo = min(curve.count - 2, Int(pos.rounded(.down)))
            let frac = pos - Float(lo)
            out.append(curve[lo] * (1.0 - frac) + curve[lo + 1] * frac)
        }
        out.append(0.0)
        return out
    }

    private static func exponentialShift(t: Float, mu: Float) -> Float {
        if t <= 0 { return 0.0 }
        if t >= 1 { return 1.0 }
        let expMu = exp(mu)
        return expMu / (expMu + (1.0 / t) - 1.0)
    }
}

struct LTX25RunContext {
    let directory: URL
    let request: VideoGenerationRequest
    let plan: VideoExecutionPlan
    let expectedEpoch: Int
    let schedulerConfig: LTX25SchedulerConfig
    let continuation: AsyncThrowingStream<VideoGenerationEvent, any Error>.Continuation

    var effectiveGuidance: Float {
        schedulerConfig.isDistilled ? 1.0 : Float(request.config.guidanceScale)
    }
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

struct LTX25DenoiseGeometry: Sendable {
    let fLat: Int
    let hLat: Int
    let wLat: Int
    let audioFrames: Int
    let fps: Float
    let steps: Int
    let sigmas: [Float]
    let guidance: Float
    let guidanceRescale: Float

    init(ctx: LTX25RunContext, realCfg: LTX25RealConfig) {
        let tScale = max(1, realCfg.vaeScaleFactors.first ?? 8)
        let hScale = max(1, realCfg.vaeScaleFactors.count > 1 ? realCfg.vaeScaleFactors[1] : 32)
        let wScale = max(1, realCfg.vaeScaleFactors.last ?? 32)
        self.fLat = max(1, (max(0, ctx.request.frames - 1) / tScale) + 1)
        self.hLat = max(1, ctx.request.height / hScale)
        self.wLat = max(1, ctx.request.width / wScale)
        let reqFPS = max(1, ctx.request.fps)
        self.fps = Float(reqFPS)
        let durationSec = Double(ctx.request.frames) / Double(reqFPS)
        self.audioFrames = max(1, Int((durationSec * realCfg.audioLatentsPerSecond).rounded()))
        self.steps = max(1, ctx.request.steps)
        self.sigmas = ctx.schedulerConfig.buildSigmas(steps: self.steps, imageSeqLen: self.fLat * self.hLat * self.wLat)
        self.guidance = ctx.effectiveGuidance
        self.guidanceRescale = self.guidance > 1.0 ? 0.7 : 0.0
    }
}

struct LTX25DenoiseStepInput {
    let videoLatents: MLXArray
    let audioLatents: MLXArray
    let cond: LTX25Phase1Conditioning
    let timestep: Float
    let frames: Int
    let height: Int
    let width: Int
    let fps: Float
    let guidance: Float
    let guidanceRescale: Float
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
        let schedCfg = LTX25SchedulerConfig.load(from: directory)
        let ctx = LTX25RunContext(
            directory: directory,
            request: request,
            plan: plan,
            expectedEpoch: expectedEpoch,
            schedulerConfig: schedCfg,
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
        if ctx.effectiveGuidance > 1.0 {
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
            let minSeqLen = multiple >= 128 ? 1024 : multiple
            let cond = try mapPositiveAndNegative(batch) { states throws(BasaltError) in
                let (padded, mask) = LTX25Gemma4TextEncoder.padHiddenStatesToMultiple(
                    states, multiple: multiple, minLength: minSeqLen
                )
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
        let geom = LTX25DenoiseGeometry(ctx: ctx, realCfg: realCfg)
        let keys = MLXRandom.split(key: MLXRandom.key(Self.resolveSeed(ctx.request)), into: 2)
        var vLat = MLXRandom.normal([1, geom.fLat * geom.hLat * geom.wLat, realCfg.inChannels], dtype: .float32, key: keys[0])
        var aLat = MLXRandom.normal([1, geom.audioFrames, realCfg.audioInChannels], dtype: .float32, key: keys[1])
        for step in 0 ..< geom.steps {
            try Task.checkCancellation()
            try checkEpoch(ctx.expectedEpoch)
            let dt = geom.sigmas[step + 1] - geom.sigmas[step]
            let stepInput = LTX25DenoiseStepInput(
                videoLatents: vLat,
                audioLatents: aLat,
                cond: cond,
                timestep: geom.sigmas[step],
                frames: geom.fLat,
                height: geom.hLat,
                width: geom.wLat,
                fps: geom.fps,
                guidance: geom.guidance,
                guidanceRescale: geom.guidanceRescale
            )
            let (vVel, aVel) = evaluateVelocityWithCFG(transformer: transformer, input: stepInput)
            vLat = vLat + dt * vVel
            aLat = aLat + dt * aVel
            eval(vLat, aLat)
            ctx.continuation.yield(.progress(VideoGenerationProgress(
                phase: .denoising, step: step + 1, totalSteps: geom.steps,
                message: "LTX-2.5 real DiT step \(step + 1)/\(geom.steps)"
            )))
            await Task.yield()
        }
        let grid = vLat.reshaped(1, geom.fLat, geom.hLat, geom.wLat, realCfg.outChannels)
        eval(grid)
        await recordEvent(.completed(.denoising))
        return LTX25LatentBatch(grid: grid, frames: geom.fLat, height: geom.hLat, width: geom.wLat)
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
            grid: grid,
            fps: input.fps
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
            grid: grid,
            fps: input.fps
        )
        let vGuided = Self.guidedVelocity(
            sample: input.videoLatents,
            posVel: vel.video.asType(.float32),
            negVel: uncond.video.asType(.float32),
            sigma: input.timestep,
            scale: input.guidance,
            rescale: input.guidanceRescale
        )
        let aGuided = Self.guidedVelocity(
            sample: input.audioLatents,
            posVel: vel.audio.asType(.float32),
            negVel: uncond.audio.asType(.float32),
            sigma: input.timestep,
            scale: input.guidance,
            rescale: input.guidanceRescale
        )
        return (vGuided, aGuided)
    }

    private static func guidedVelocity(
        sample: MLXArray,
        posVel: MLXArray,
        negVel: MLXArray,
        sigma: Float,
        scale: Float,
        rescale: Float
    ) -> MLXArray {
        guard rescale > 0, sigma > 1e-5 else {
            return negVel + scale * (posVel - negVel)
        }
        let x0Pos = sample - posVel * sigma
        let x0Neg = sample - negVel * sigma
        let x0Cfg = x0Pos + (scale - Float(1.0)) * (x0Pos - x0Neg)
        let stdPos = sqrt(maximum(variance(x0Pos, axes: [1, 2], keepDims: true), MLXArray(Float(1e-12))))
        let stdCfg = sqrt(maximum(variance(x0Cfg, axes: [1, 2], keepDims: true), MLXArray(Float(1e-12))))
        let x0Rescaled = x0Cfg * (stdPos / stdCfg)
        let x0Out = rescale * x0Rescaled + (Float(1.0) - rescale) * x0Cfg
        return (sample - x0Out) / sigma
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
