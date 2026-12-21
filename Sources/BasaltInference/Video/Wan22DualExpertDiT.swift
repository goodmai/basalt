import BasaltCore
import Foundation
import MLX
import MLXNN

public struct Wan22ExpertTrace: Sendable, Codable, Equatable, Hashable {
    public let steps: [Wan22DenoiseStepDecision]
    public let switchStepIndex: Int?
    public let highNoiseStepCount: Int
    public let lowNoiseStepCount: Int
    public let transitionCount: Int

    public init(steps: [Wan22DenoiseStepDecision], transitionCount: Int) {
        self.steps = steps
        self.switchStepIndex = steps.switchStepIndex
        self.highNoiseStepCount = steps.highNoiseStepCount
        self.lowNoiseStepCount = steps.lowNoiseStepCount
        self.transitionCount = transitionCount
    }
}

public struct Wan22DenoiseDecodeResult {
    public let decodedFrames: MLXArray
    public let denoisedLatents: MLXArray
    public let trace: Wan22ExpertTrace

    public init(decodedFrames: MLXArray, denoisedLatents: MLXArray, trace: Wan22ExpertTrace) {
        self.decodedFrames = decodedFrames
        self.denoisedLatents = denoisedLatents
        self.trace = trace
    }
}

public final class Wan22DualExpertDiTModel: Module {
    public let configuration: VideoDiTConfiguration
    public let snrConfig: Wan22SNRScheduleConfig
    @ModuleInfo(key: "video_in") var videoIn: Linear
    @ModuleInfo(key: "time_proj") var timeProj: Linear
    @ModuleInfo(key: "high_noise_blocks") var highNoiseBlocks: [JointAVAttentionBlock]
    @ModuleInfo(key: "low_noise_blocks") var lowNoiseBlocks: [JointAVAttentionBlock]
    @ModuleInfo(key: "final_norm") var finalNorm: RMSNorm
    @ModuleInfo(key: "video_out") var videoOut: Linear

    public init(
        _ configuration: VideoDiTConfiguration,
        snrConfig: Wan22SNRScheduleConfig? = nil
    ) {
        self.configuration = configuration
        self.snrConfig = snrConfig ?? Wan22SNRScheduleConfig(
            snrBoundaryTimestep: configuration.resolvedSNRBoundaryTimestep
        )
        let d = configuration.hiddenSize
        self._videoIn.wrappedValue = Linear(configuration.videoChannels, d)
        self._timeProj.wrappedValue = Linear(8, d)
        self._highNoiseBlocks.wrappedValue = (0 ..< configuration.numHiddenLayers).map { _ in
            JointAVAttentionBlock(
                dimensions: d,
                heads: configuration.numAttentionHeads,
                intermediate: configuration.intermediateSize
            )
        }
        self._lowNoiseBlocks.wrappedValue = (0 ..< configuration.numHiddenLayers).map { _ in
            JointAVAttentionBlock(
                dimensions: d,
                heads: configuration.numAttentionHeads,
                intermediate: configuration.intermediateSize
            )
        }
        self._finalNorm.wrappedValue = RMSNorm(dimensions: d)
        self._videoOut.wrappedValue = Linear(d, configuration.videoChannels)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(VideoDiTConfiguration.self, from: data)
        self.init(decoded)
    }

    public func predictVelocity(
        videoLatents: MLXArray,
        textTokens: MLXArray,
        timestep: Float
    ) -> (velocity: MLXArray, activeExpert: Wan22NoiseExpert) {
        let is5D = videoLatents.ndim == 5
        let originalShape = videoLatents.shape
        let flatLatents: MLXArray = if is5D {
            videoLatents.reshaped(
                originalShape[0],
                originalShape[1] * originalShape[2] * originalShape[3],
                originalShape[4]
            )
        } else {
            videoLatents
        }
        let tBias = timeProj(VideoTimestepEmbedder.embed8(timestep))
            .asType(flatLatents.dtype)
            .expandedDimensions(axis: 1)
        let vTok = videoIn(flatLatents) + tBias
        let nTxt = textTokens.dim(1)
        var seq = concatenated([textTokens.asType(vTok.dtype), vTok], axis: 1)
        let expert = Wan22SNRRouterCore.selectExpert(timestep: timestep, config: snrConfig)
        let activeBlocks = expert == .highNoiseLayout ? highNoiseBlocks : lowNoiseBlocks
        for block in activeBlocks {
            seq = block(seq)
        }
        let normed = finalNorm(seq)
        let vSlice = normed[0..., nTxt..., 0...]
        let out = videoOut(vSlice)
        let velocity = is5D ? out.reshaped(originalShape) : out
        return (velocity, expert)
    }

    public func denoiseAndDecode(
        initialLatents: MLXArray,
        textTokens: MLXArray,
        numSteps: Int,
        vae: Causal3DVAE,
        temporalChunkLatents: Int = 1
    ) throws(BasaltError) -> Wan22DenoiseDecodeResult {
        try validateDenoiseInputs(initialLatents: initialLatents, textTokens: textTokens, vae: vae)
        let decisions = try Wan22SNRRouterCore.planDenoisingSchedule(numSteps: numSteps, config: snrConfig)
        var latents = initialLatents
        var recorded: [Wan22DenoiseStepDecision] = []
        recorded.reserveCapacity(decisions.count)
        var transitionCount = 0
        var prevExpert: Wan22NoiseExpert?
        for decision in decisions {
            let (velocity, activeExpert) = predictVelocity(
                videoLatents: latents,
                textTokens: textTokens,
                timestep: decision.timestep
            )
            latents = latents - decision.dt * velocity
            eval(latents)
            let switched = prevExpert != nil && prevExpert != activeExpert
            if switched { transitionCount += 1 }
            prevExpert = activeExpert
            recorded.append(
                Wan22DenoiseStepDecision(
                    stepIndex: decision.stepIndex,
                    timestep: decision.timestep,
                    nextTimestep: decision.nextTimestep,
                    logSNR: decision.logSNR,
                    expert: activeExpert,
                    isSwitchStep: switched
                )
            )
        }
        let decodedFrames = try vae.decodeStreaming(latents, temporalChunkLatents: temporalChunkLatents)
        eval(decodedFrames)
        let trace = Wan22ExpertTrace(steps: recorded, transitionCount: transitionCount)
        return Wan22DenoiseDecodeResult(
            decodedFrames: decodedFrames,
            denoisedLatents: latents,
            trace: trace
        )
    }

    private func validateDenoiseInputs(
        initialLatents: MLXArray,
        textTokens: MLXArray,
        vae: Causal3DVAE
    ) throws(BasaltError) {
        guard initialLatents.ndim == 5 else {
            throw .invalidRequestStructure(
                details: "Wan22DualExpertDiTModel expects 5D [B, T, H, W, C] latents, got \(initialLatents.ndim)D"
            )
        }
        guard initialLatents.dim(4) == configuration.videoChannels else {
            throw .invalidRequestStructure(
                details: "Expected \(configuration.videoChannels) video latent channels, got \(initialLatents.dim(4))"
            )
        }
        guard textTokens.ndim == 3,
              textTokens.dim(0) == initialLatents.dim(0),
              textTokens.dim(2) == configuration.hiddenSize else {
            throw .invalidRequestStructure(
                details: "Expected textTokens shape [\(initialLatents.dim(0)), N, \(configuration.hiddenSize)], got \(textTokens.shape)"
            )
        }
        guard vae.config.latentChannels == configuration.videoChannels else {
            throw .invalidRequestStructure(
                details: "VAE latentChannels (\(vae.config.latentChannels)) must match model videoChannels (\(configuration.videoChannels))"
            )
        }
    }
}

extension PhasedVideoRunnerActor {
    public nonisolated func planWan22SNRSchedule(
        steps: Int,
        config: Wan22SNRScheduleConfig = Wan22SNRScheduleConfig()
    ) throws(BasaltError) -> Wan22SNRSchedulePlan? {
        guard descriptor.isWan22DualExpert else { return nil }
        let validConfig = try config.validated()
        let decisions = try Wan22SNRRouterCore.planDenoisingSchedule(numSteps: steps, config: validConfig)
        return Wan22SNRSchedulePlan(config: validConfig, decisions: decisions)
    }
}
