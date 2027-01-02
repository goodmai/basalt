import Foundation

extension QwenAudioPayloadAudio {
    static func prevalidateWAVHeader(
        _ rawBytes: Data,
        expectedRate: Int?
    ) throws(BasaltError) {
        let raw = rawBytes.bytes
        guard raw.byteCount >= 44,
              readTag(raw, at: 0) == 0x4646_4952,
              readTag(raw, at: 8) == 0x4556_4157 else {
            throw .invalidRequestStructure(details: "WAV header must start with RIFF....WAVE")
        }
        var cursor = 12
        var format: (channels: Int, rate: Int, bits: Int)?
        while cursor + 8 <= raw.byteCount {
            let tag = readTag(raw, at: cursor)
            let size = Int(readU32(raw, at: cursor + 4))
            let start = cursor + 8
            guard size >= 0, size <= raw.byteCount - start else {
                throw .invalidRequestStructure(details: "WAV chunk exceeds buffer bounds")
            }
            if tag == 0x2074_6D66 {
                guard size >= 16, readU16(raw, at: start) == 1 else {
                    throw .invalidRequestStructure(details: "WAV fmt chunk must be uncompressed PCM (format 1)")
                }
                let rate = Int(readU32(raw, at: start + 4))
                try validateHeaderRate(rate, expectedRate: expectedRate)
                format = (Int(readU16(raw, at: start + 2)), rate, Int(readU16(raw, at: start + 14)))
            } else if tag == 0x6174_6164, let fmt = format {
                try validateWAVDataSize(size, channels: fmt.channels, rate: fmt.rate, bits: fmt.bits)
                return
            }
            let pad = size.isMultiple(of: 2) ? 0 : 1
            guard start + size <= raw.byteCount - pad else { break }
            cursor = start + size + pad
        }
        throw .invalidRequestStructure(details: "WAV buffer is missing fmt or data chunk")
    }

    static func prevalidatePCMBounds(_ byteCount: Int, sampleRate: Int) throws(BasaltError) {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .invalidRequestStructure(details: "qwen audio sample_rate must be in \(AudioChunk.validSampleRateRange) Hz")
        }
        guard byteCount.isMultiple(of: 2) else {
            throw .invalidRequestStructure(details: "PCM16LE byte length must be even, got \(byteCount)")
        }
        try validateSampleCountBounds(byteCount / 2, sampleRate: sampleRate)
    }

    private static func validateHeaderRate(_ rate: Int, expectedRate: Int?) throws(BasaltError) {
        guard AudioChunk.validSampleRateRange.contains(rate) else {
            throw .invalidRequestStructure(details: "qwen audio sample_rate must be in \(AudioChunk.validSampleRateRange) Hz")
        }
        if let expectedRate, expectedRate != rate {
            throw .invalidRequestStructure(details: "qwen audio sample_rate (\(expectedRate)) disagrees with WAV header (\(rate))")
        }
    }

    private static func validateWAVDataSize(_ byteSize: Int, channels: Int, rate: Int, bits: Int) throws(BasaltError) {
        guard channels >= 1, bits == 16, byteSize.isMultiple(of: channels * 2) else {
            throw .invalidRequestStructure(details: "WAV PCM data must be 16-bit with valid channel alignment")
        }
        try validateSampleCountBounds(byteSize / (channels * 2), sampleRate: rate)
    }

    private static func validateSampleCountBounds(_ sampleCount: Int, sampleRate: Int) throws(BasaltError) {
        guard sampleCount > 0 else {
            throw .invalidRequestStructure(details: "qwen audio decoded to empty samples")
        }
        let maxSource = Int(Double(sampleRate) * maxAudioDurationSeconds)
        let maxTarget = Int(Double(targetSampleRate) * maxAudioDurationSeconds)
        guard sampleCount <= maxSource,
              let projected = AudioChunk.projectedSampleCount(inputSamples: sampleCount, sourceRate: sampleRate, targetRate: targetSampleRate),
              projected > 0, projected <= maxTarget else {
            throw .invalidRequestStructure(details: "qwen audio exceeds maximum duration of \(Int(maxAudioDurationSeconds)) seconds")
        }
    }

    private static func readU16(_ raw: RawSpan, at offset: Int) -> UInt16 {
        UInt16(raw[offset]) | (UInt16(raw[offset + 1]) << 8)
    }

    private static func readU32(_ raw: RawSpan, at offset: Int) -> UInt32 {
        UInt32(readU16(raw, at: offset)) | (UInt32(readU16(raw, at: offset + 2)) << 16)
    }

    private static func readTag(_ raw: RawSpan, at offset: Int) -> UInt32 {
        readU32(raw, at: offset)
    }
}
