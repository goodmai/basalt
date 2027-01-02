import BasaltCore
import Foundation

public struct QwenAudio4LiveAudioFrame: Sendable, Codable, Equatable {
    public static let maxFrameSamples = 192_000, maxFrameDurationMs = 60_000.0
    public var pcmSamples: [Float]
    public var sampleRate: Int
    public var toneConfidence, frameDurationMs: Double?
    public var assistantSpeaking: Bool

    public init(
        pcmSamples: [Float], sampleRate: Int = SpeechRequest.defaultSampleRate,
        toneConfidence: Double? = nil, assistantSpeaking: Bool = false, frameDurationMs: Double? = nil
    ) {
        (self.pcmSamples, self.sampleRate, self.toneConfidence, self.assistantSpeaking, self.frameDurationMs) =
            (pcmSamples, sampleRate, toneConfidence, assistantSpeaking, frameDurationMs)
    }

    public func validatedDurationMs() throws(BasaltError) -> Double {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else { throw .invalidRequestStructure(details: "qwen4-live: frame sample_rate out of range") }
        guard !pcmSamples.isEmpty, pcmSamples.count <= Self.maxFrameSamples else { throw .invalidRequestStructure(details: "qwen4-live: pcm_samples count out of bounds") }
        guard pcmSamples.allSatisfy({ $0.isFinite }) else { throw .invalidRequestStructure(details: "qwen4-live: pcm_samples must be finite") }
        if let explicit = frameDurationMs {
            guard explicit.isFinite, explicit > 0.0, explicit <= Self.maxFrameDurationMs else { throw .invalidRequestStructure(details: "qwen4-live: invalid frame_duration_ms") }
            return explicit
        }
        return Double(pcmSamples.count) * 1_000.0 / Double(sampleRate)
    }

    public static func computeEnergyDB(_ samples: [Float]) -> Double {
        guard !samples.isEmpty else { return QwenAudio4LiveThresholds.minEnergyDB }
        var sumSq = 0.0, count = 0
        for sample in samples where sample.isFinite {
            let clamped = min(1.0, max(-1.0, Double(sample)))
            sumSq += clamped * clamped
            count += 1
        }
        guard count > 0 else { return QwenAudio4LiveThresholds.minEnergyDB }
        let rms = (sumSq / Double(count)).squareRoot()
        guard rms > 1e-6 else { return QwenAudio4LiveThresholds.minEnergyDB }
        return min(QwenAudio4LiveThresholds.maxEnergyDB, max(QwenAudio4LiveThresholds.minEnergyDB, 20.0 * log10(rms)))
    }
}
