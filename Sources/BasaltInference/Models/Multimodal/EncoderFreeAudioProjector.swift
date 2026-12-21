import BasaltCore
import Foundation
import MLX
import MLXNN

public final class EncoderFreeAudioProjector: Module {
    public let configuration: RawAudioProjectionConfiguration

    @ModuleInfo(key: "input_proj") public var inputProj: Linear
    @ModuleInfo(key: "output_proj") public var outputProj: Linear
    @ModuleInfo(key: "norm") public var norm: RMSNorm?

    public init(_ config: RawAudioProjectionConfiguration, bias: Bool = true) throws(BasaltError) {
        let valid = try config.validated()
        self.configuration = valid
        self._inputProj.wrappedValue = Linear(valid.frameSamples, valid.intermediateSize, bias: bias)
        self._outputProj.wrappedValue = Linear(valid.intermediateSize, valid.hiddenSize, bias: bias)
        if valid.useRMSNorm {
            self._norm.wrappedValue = RMSNorm(dimensions: valid.hiddenSize, eps: 1e-6)
        } else {
            self._norm.wrappedValue = nil
        }
        super.init()
    }

    public func frameWaveform(
        _ waveform: MLXArray
    ) throws(BasaltError) -> (frames: MLXArray, plan: RawAudioChunkPlan) {
        guard waveform.ndim == 1 || waveform.ndim == 2 else {
            throw .invalidRequestStructure(
                details: "EncoderFreeAudioProjector expects 1D [T] or 2D [B, T] waveform, got shape \(waveform.shape)"
            )
        }
        let is1D = waveform.ndim == 1
        let pcm = is1D ? waveform.expandedDimensions(axis: 0) : waveform
        let batch = pcm.dim(0)
        let sampleCount = pcm.dim(1)
        guard batch > 0 else {
            throw .invalidRequestStructure(
                details: "EncoderFreeAudioProjector batch size must be positive, got \(batch)"
            )
        }
        let plan = try RawAudioProjectionCore.planChunks(sampleCount: sampleCount, config: configuration)
        let (perBatchExpanded, perBatchOverflow) = plan.numChunks.multipliedReportingOverflow(by: configuration.frameSamples)
        let (totalExpanded, totalOverflow) = batch.multipliedReportingOverflow(by: perBatchExpanded)
        guard plan.paddedSamples <= Int(Int32.max),
              !perBatchOverflow,
              !totalOverflow,
              perBatchExpanded <= Int(Int32.max),
              totalExpanded <= RawAudioProjectionConfiguration.maxExpandedFrameElements else {
            throw .invalidRequestStructure(
                details: "EncoderFreeAudioProjector expanded frame elements exceed budget for batch \(batch)"
            )
        }
        let padded: MLXArray = if plan.paddingTail > 0 {
            concatenated([pcm, MLXArray.zeros([batch, plan.paddingTail], dtype: pcm.dtype)], axis: 1)
        } else {
            pcm
        }
        let framed = sliceFrames(padded, batch: batch, plan: plan)
        return (is1D ? framed.squeezed(axis: 0) : framed, plan)
    }

    public func projectFrames(_ frames: MLXArray) throws(BasaltError) -> MLXArray {
        guard frames.ndim == 2 || frames.ndim == 3, frames.dim(-1) == configuration.frameSamples else {
            throw .invalidRequestStructure(
                details: "EncoderFreeAudioProjector expects [N, \(configuration.frameSamples)] or [B, N, \(configuration.frameSamples)] frames, got \(frames.shape)"
            )
        }
        let tokenCount = frames.ndim == 2 ? frames.dim(0) : frames.dim(1)
        if frames.ndim == 3 {
            guard frames.dim(0) > 0 else {
                throw .invalidRequestStructure(details: "EncoderFreeAudioProjector batch size must be positive")
            }
        }
        guard tokenCount > 0 else {
            throw .invalidRequestStructure(details: "EncoderFreeAudioProjector frames must contain at least one token")
        }
        guard tokenCount <= configuration.maxOutputTokens else {
            throw .contextLengthExceeded(maxTokens: configuration.maxOutputTokens, requested: tokenCount)
        }
        guard frames.size <= RawAudioProjectionConfiguration.maxExpandedFrameElements else {
            throw .invalidRequestStructure(
                details: "EncoderFreeAudioProjector frames element count \(frames.size) exceeds budget (\(RawAudioProjectionConfiguration.maxExpandedFrameElements))"
            )
        }
        let hidden = MLXNN.gelu(inputProj(frames))
        let projected = outputProj(hidden)
        if let norm {
            return norm(projected)
        }
        return projected
    }

    public func callAsFunction(_ waveform: MLXArray) throws(BasaltError) -> MLXArray {
        let (frames, _) = try frameWaveform(waveform)
        return try projectFrames(frames)
    }

    public func interleaveWithTextEmbeddings(
        textEmbeddings: MLXArray,
        audioTokens: MLXArray,
        insertOffset: Int
    ) throws(BasaltError) -> MLXArray {
        guard audioTokens.ndim == 2 || audioTokens.ndim == 3, audioTokens.dim(-1) == configuration.hiddenSize else {
            throw .invalidRequestStructure(
                details: "EncoderFreeAudioProjector expects audioTokens trailing dim \(configuration.hiddenSize), got \(audioTokens.shape)"
            )
        }
        return try Self.interleaveWithTextEmbeddings(
            textEmbeddings: textEmbeddings,
            audioTokens: audioTokens,
            insertOffset: insertOffset
        )
    }

    private func sliceFrames(_ padded: MLXArray, batch: Int, plan: RawAudioChunkPlan) -> MLXArray {
        if configuration.hopSamples == configuration.frameSamples {
            return padded.reshaped(batch, plan.numChunks, configuration.frameSamples)
        }
        let chunkIds = MLXArray(Int32(0) ..< Int32(plan.numChunks))
        let frameOffsets = MLXArray(Int32(0) ..< Int32(configuration.frameSamples))
        let gatherIndices = (
            chunkIds.expandedDimensions(axis: 1) * Int32(configuration.hopSamples)
                + frameOffsets.expandedDimensions(axis: 0)
        ).reshaped(plan.numChunks * configuration.frameSamples)
        return padded.take(gatherIndices, axis: 1)
            .reshaped(batch, plan.numChunks, configuration.frameSamples)
    }
}

extension EncoderFreeAudioProjector {
    public static func interleaveWithTextEmbeddings(
        textEmbeddings: MLXArray,
        audioTokens: MLXArray,
        insertOffset: Int
    ) throws(BasaltError) -> MLXArray {
        guard textEmbeddings.ndim == audioTokens.ndim, textEmbeddings.ndim == 2 || textEmbeddings.ndim == 3 else {
            throw .invalidRequestStructure(
                details: "interleaveWithTextEmbeddings requires matching 2D or 3D tensors, got text \(textEmbeddings.shape) and audio \(audioTokens.shape)"
            )
        }
        let is2D = textEmbeddings.ndim == 2
        let text3 = is2D ? textEmbeddings.expandedDimensions(axis: 0) : textEmbeddings
        let audioRaw = is2D ? audioTokens.expandedDimensions(axis: 0) : audioTokens
        guard text3.dim(0) == audioRaw.dim(0) else {
            throw .invalidRequestStructure(
                details: "interleaveWithTextEmbeddings batch mismatch: text \(text3.dim(0)) vs audio \(audioRaw.dim(0))"
            )
        }
        guard text3.dim(2) == audioRaw.dim(2) else {
            throw .invalidRequestStructure(
                details: "interleaveWithTextEmbeddings hiddenSize mismatch: text \(text3.dim(2)) vs audio \(audioRaw.dim(2))"
            )
        }
        let textLen = text3.dim(1)
        guard insertOffset >= 0, insertOffset <= textLen else {
            throw .invalidRequestStructure(
                details: "interleaveWithTextEmbeddings insertOffset \(insertOffset) out of bounds 0...\(textLen)"
            )
        }
        let audio3 = audioRaw.dtype == text3.dtype ? audioRaw : audioRaw.asType(text3.dtype)
        let merged = mergeAudioIntoText(text3, audio: audio3, insertOffset: insertOffset)
        return is2D ? merged.squeezed(axis: 0) : merged
    }

    private static func mergeAudioIntoText(
        _ text3: MLXArray,
        audio: MLXArray,
        insertOffset: Int
    ) -> MLXArray {
        let textLen = text3.dim(1)
        let audioLen = audio.dim(1)
        if audioLen == 0 {
            return text3
        }
        if textLen == 0 {
            return audio
        }
        if insertOffset == 0 {
            return concatenated([audio, text3], axis: 1)
        }
        if insertOffset == textLen {
            return concatenated([text3, audio], axis: 1)
        }
        let prefix = text3[0..., 0 ..< insertOffset, 0...]
        let suffix = text3[0..., insertOffset..., 0...]
        return concatenated([prefix, audio, suffix], axis: 1)
    }
}
