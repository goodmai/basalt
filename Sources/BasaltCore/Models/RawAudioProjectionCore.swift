import Foundation

public struct RawAudioProjectionConfiguration: Sendable, Codable, Equatable {
    public static let validSampleRateRange: ClosedRange<Int> = 8_000 ... 192_000
    public static let maxExpandedFrameElements: Int = 64_000_000

    public var sampleRate: Int
    public var frameSamples: Int
    public var hopSamples: Int
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var maxOutputTokens: Int
    public var useRMSNorm: Bool = true

    enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate"
        case frameSamples = "frame_samples"
        case hopSamples = "hop_samples"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case maxOutputTokens = "max_output_tokens"
        case useRMSNorm = "use_rms_norm"
    }

    public init(
        sampleRate: Int = 16_000,
        frameSamples: Int = 320,
        hopSamples: Int = 320,
        hiddenSize: Int,
        intermediateSize: Int,
        maxOutputTokens: Int = 4096
    ) {
        self.sampleRate = sampleRate
        self.frameSamples = frameSamples
        self.hopSamples = hopSamples
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.maxOutputTokens = maxOutputTokens
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.sampleRate = try container.decodeIfPresent(Int.self, forKey: .sampleRate) ?? 16_000
        self.frameSamples = try container.decodeIfPresent(Int.self, forKey: .frameSamples) ?? 320
        self.hopSamples = try container.decodeIfPresent(Int.self, forKey: .hopSamples) ?? 320
        self.hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        self.intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        self.maxOutputTokens = try container.decodeIfPresent(Int.self, forKey: .maxOutputTokens) ?? 4096
        self.useRMSNorm = try container.decodeIfPresent(Bool.self, forKey: .useRMSNorm) ?? true
    }

    @discardableResult
    public func validated(path: String = "raw_audio_projection") throws(BasaltError) -> Self {
        guard Self.validSampleRateRange.contains(sampleRate) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "sample_rate (\(sampleRate)) must be within \(Self.validSampleRateRange.lowerBound)...\(Self.validSampleRateRange.upperBound) Hz"
            )
        }
        guard frameSamples > 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "frame_samples must be positive, got \(frameSamples)"
            )
        }
        guard hopSamples > 0, hopSamples <= frameSamples else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "hop_samples (\(hopSamples)) must be in 1...\(frameSamples)"
            )
        }
        guard hiddenSize > 0, intermediateSize > 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "hidden_size (\(hiddenSize)) and intermediate_size (\(intermediateSize)) must be positive"
            )
        }
        guard maxOutputTokens > 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "max_output_tokens must be positive, got \(maxOutputTokens)"
            )
        }
        return self
    }
}

public struct RawAudioChunkPlan: Sendable, Codable, Equatable {
    public let numChunks: Int
    public let paddedSamples: Int
    public let paddingTail: Int
    public let chunkDurationMs: Double

    public init(
        numChunks: Int,
        paddedSamples: Int,
        paddingTail: Int,
        chunkDurationMs: Double
    ) {
        self.numChunks = numChunks
        self.paddedSamples = paddedSamples
        self.paddingTail = paddingTail
        self.chunkDurationMs = chunkDurationMs
    }
}

public enum RawAudioProjectionCore: Sendable {
    public static func planChunks(
        sampleCount: Int,
        config: RawAudioProjectionConfiguration
    ) throws(BasaltError) -> RawAudioChunkPlan {
        let valid = try config.validated()
        guard sampleCount > 0 else {
            throw .invalidRequestStructure(
                details: "raw audio sampleCount must be positive, got \(sampleCount)"
            )
        }
        let numChunks: Int
        if sampleCount <= valid.frameSamples {
            numChunks = 1
        } else {
            let remaining = sampleCount - valid.frameSamples
            let extra = (remaining - 1) / valid.hopSamples + 1
            numChunks = 1 + extra
        }
        guard numChunks <= valid.maxOutputTokens else {
            throw .contextLengthExceeded(maxTokens: valid.maxOutputTokens, requested: numChunks)
        }
        let (strideSpan, mulOverflow) = (numChunks - 1).multipliedReportingOverflow(by: valid.hopSamples)
        let (paddedSamples, addOverflow) = strideSpan.addingReportingOverflow(valid.frameSamples)
        guard !mulOverflow, !addOverflow, paddedSamples >= sampleCount else {
            throw .invalidRequestStructure(
                details: "raw audio chunk framing overflow for sampleCount \(sampleCount)"
            )
        }
        let (expandedElements, expOverflow) = numChunks.multipliedReportingOverflow(by: valid.frameSamples)
        guard !expOverflow,
              expandedElements <= RawAudioProjectionConfiguration.maxExpandedFrameElements,
              expandedElements <= Int(Int32.max) else {
            throw .invalidRequestStructure(
                details: "raw audio expanded frame elements exceed budget (\(RawAudioProjectionConfiguration.maxExpandedFrameElements))"
            )
        }
        let paddingTail = paddedSamples - sampleCount
        let chunkDurationMs = Double(valid.frameSamples) * 1000.0 / Double(valid.sampleRate)
        return RawAudioChunkPlan(
            numChunks: numChunks,
            paddedSamples: paddedSamples,
            paddingTail: paddingTail,
            chunkDurationMs: chunkDurationMs
        )
    }

    public static func frameRawAudioReference(
        samples: [Double],
        config: RawAudioProjectionConfiguration
    ) throws(BasaltError) -> [[Double]] {
        let plan = try planChunks(sampleCount: samples.count, config: config)
        var padded = samples
        if plan.paddingTail > 0 {
            padded.append(contentsOf: repeatElement(0.0, count: plan.paddingTail))
        }
        var frames: [[Double]] = []
        frames.reserveCapacity(plan.numChunks)
        for chunkIdx in 0 ..< plan.numChunks {
            let start = chunkIdx * config.hopSamples
            let end = start + config.frameSamples
            frames.append(Array(padded[start ..< end]))
        }
        return frames
    }
}
