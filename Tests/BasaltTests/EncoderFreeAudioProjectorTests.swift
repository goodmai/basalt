import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum RawAudioTestHelpers {
    static func syntheticWaveform(count: Int, seed: UInt64) -> [Double] {
        var rng = SplitMix64(seed: seed)
        let scale = 1.0 / Double(UInt64(1) << 53)
        return (0 ..< count).map { idx in
            let uniform = Double(rng.next() >> 11) * scale * 2.0 - 1.0
            let tone = Foundation.sin(Double(idx) * 0.13) * 0.5
            return (uniform + tone) * 0.5
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func allElementsFinite(_ array: MLXArray) -> Bool {
        let finite = isFinite(array).all()
        eval(finite)
        return finite.item(Bool.self)
    }
}

@Suite("Encoder-free raw-audio chunk projection and multimodal interleaving (#816)", .serialized)
struct EncoderFreeAudioProjectorTests {
    @Test("Configuration enforces DJ-14 sample-rate bounds 8_000...192_000 Hz, positive dimensions, and Codable round-trip")
    func configurationValidationAndCodable() throws {
        for validRate in [8_000, 16_000, 48_000, 192_000] {
            let cfg = RawAudioProjectionConfiguration(
                sampleRate: validRate,
                frameSamples: 320,
                hopSamples: 160,
                hiddenSize: 64,
                intermediateSize: 128
            )
            let validated = try cfg.validated()
            #expect(validated.sampleRate == validRate)
        }

        for badRate in [0, -16_000, 7_999, 192_001, 1_000_000] {
            let cfg = RawAudioProjectionConfiguration(
                sampleRate: badRate,
                frameSamples: 320,
                hopSamples: 320,
                hiddenSize: 64,
                intermediateSize: 128
            )
            #expect(throws: BasaltError.self) {
                _ = try cfg.validated()
            }
        }

        let badHop = RawAudioProjectionConfiguration(
            sampleRate: 16_000,
            frameSamples: 160,
            hopSamples: 320,
            hiddenSize: 64,
            intermediateSize: 128
        )
        #expect(throws: BasaltError.self) { _ = try badHop.validated() }

        let badFrame = RawAudioProjectionConfiguration(
            sampleRate: 16_000,
            frameSamples: 0,
            hopSamples: 1,
            hiddenSize: 64,
            intermediateSize: 128
        )
        #expect(throws: BasaltError.self) { _ = try badFrame.validated() }

        let badMaxTokens = RawAudioProjectionConfiguration(
            sampleRate: 16_000,
            frameSamples: 320,
            hopSamples: 320,
            hiddenSize: 64,
            intermediateSize: 128,
            maxOutputTokens: 0
        )
        #expect(throws: BasaltError.self) { _ = try badMaxTokens.validated() }

        var original = RawAudioProjectionConfiguration(
            sampleRate: 24_000,
            frameSamples: 480,
            hopSamples: 240,
            hiddenSize: 96,
            intermediateSize: 192,
            maxOutputTokens: 1024
        )
        original.useRMSNorm = false
        let encoded = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(RawAudioProjectionConfiguration.self, from: encoded)
        #expect(decoded == original)
    }

    @Test("planChunks enforces DJ-14 maxOutputTokens cap and rejects empty waveforms")
    func planChunksBoundsAndTokenCap() throws {
        let cfg = RawAudioProjectionConfiguration(
            sampleRate: 16_000,
            frameSamples: 320,
            hopSamples: 160,
            hiddenSize: 64,
            intermediateSize: 128,
            maxOutputTokens: 4
        )
        let exactCap = try RawAudioProjectionCore.planChunks(sampleCount: 800, config: cfg)
        #expect(exactCap.numChunks == 4)
        #expect(exactCap.paddedSamples == 800)
        #expect(exactCap.paddingTail == 0)
        #expect(abs(exactCap.chunkDurationMs - 20.0) < 1e-9)

        #expect(throws: BasaltError.self) {
            _ = try RawAudioProjectionCore.planChunks(sampleCount: 801, config: cfg)
        }
        #expect(throws: BasaltError.self) {
            _ = try RawAudioProjectionCore.planChunks(sampleCount: 0, config: cfg)
        }
        #expect(throws: BasaltError.self) {
            _ = try RawAudioProjectionCore.planChunks(sampleCount: -10, config: cfg)
        }
    }

    @Test("MLX raw-audio framing and tail zero-padding match CPU Double reference within 1e-5 for non-overlapping and strided hops")
    func framingParityAgainstCPUReference() throws {
        let cases: [(frame: Int, hop: Int, sampleCount: Int, seed: UInt64)] = [
            (32, 32, 64, 81601),
            (32, 32, 75, 81602),
            (32, 32, 13, 81603),
            (32, 16, 64, 81604),
            (32, 16, 75, 81605),
            (24, 8, 53, 81606),
        ]
        for entry in cases {
            let cfg = RawAudioProjectionConfiguration(
                sampleRate: 16_000,
                frameSamples: entry.frame,
                hopSamples: entry.hop,
                hiddenSize: 32,
                intermediateSize: 64
            )
            let projector = try EncoderFreeAudioProjector(cfg)
            let row0 = RawAudioTestHelpers.syntheticWaveform(count: entry.sampleCount, seed: entry.seed)
            let row1 = RawAudioTestHelpers.syntheticWaveform(count: entry.sampleCount, seed: entry.seed + 1000)
            let ref0 = try RawAudioProjectionCore.frameRawAudioReference(samples: row0, config: cfg)
            let ref1 = try RawAudioProjectionCore.frameRawAudioReference(samples: row1, config: cfg)

            let flatBatch = (row0 + row1).map(Float.init)
            let pcm = MLXArray(flatBatch, [2, entry.sampleCount])
            let (frames, plan) = try projector.frameWaveform(pcm)
            eval(frames)

            #expect(frames.shape == [2, plan.numChunks, entry.frame])
            #expect(ref0.count == plan.numChunks)
            #expect(ref1.count == plan.numChunks)

            let expectedFlat = (ref0.flatMap { $0 } + ref1.flatMap { $0 }).map(Float.init)
            let expectedTensor = MLXArray(expectedFlat, [2, plan.numChunks, entry.frame])
            #expect(RawAudioTestHelpers.maxAbsDiff(frames, expectedTensor) < 1e-5)

            let (frames1D, plan1D) = try projector.frameWaveform(MLXArray(row0.map(Float.init), [entry.sampleCount]))
            eval(frames1D)
            #expect(plan1D == plan)
            #expect(frames1D.shape == [plan.numChunks, entry.frame])
            #expect(RawAudioTestHelpers.maxAbsDiff(frames1D, frames[0]) == 0)
        }
    }
}

extension EncoderFreeAudioProjectorTests {
    @Test("EncoderFreeAudioProjector produces deterministic finite projections with and without RMSNorm")
    func deterministicProjectionAndRMSNorm() throws {
        for useRMSNorm in [true, false] {
            var cfg = RawAudioProjectionConfiguration(
                sampleRate: 16_000,
                frameSamples: 32,
                hopSamples: 16,
                hiddenSize: 48,
                intermediateSize: 96
            )
            cfg.useRMSNorm = useRMSNorm
            let projector = try withRandomState(MLXRandom.RandomState(seed: 81620)) {
                try EncoderFreeAudioProjector(cfg)
            }
            #expect((projector.norm != nil) == useRMSNorm)

            let wave = RawAudioTestHelpers.syntheticWaveform(count: 75, seed: 81621).map(Float.init)
            let single = MLXArray(wave, [1, 75])
            let twin = concatenated([single, single], axis: 0)

            let outTwin = try projector(twin)
            let outRepeat = try projector(single)
            let (frames, plan) = try projector.frameWaveform(single)
            let manualHidden = MLXNN.gelu(projector.inputProj(frames))
            let manualRaw = projector.outputProj(manualHidden)
            let manual = projector.norm.map { $0(manualRaw) } ?? manualRaw
            eval(outTwin, outRepeat, manual)

            #expect(outTwin.shape == [2, plan.numChunks, 48])
            #expect(RawAudioTestHelpers.allElementsFinite(outTwin))
            #expect(RawAudioTestHelpers.maxAbsDiff(outTwin[0], outTwin[1]) <= 1e-6)
            #expect(RawAudioTestHelpers.maxAbsDiff(outTwin[0], outRepeat[0]) <= 1e-6)
            #expect(RawAudioTestHelpers.maxAbsDiff(outRepeat, manual) <= 1e-6)
        }

        let strictCfg = RawAudioProjectionConfiguration(
            sampleRate: 16_000,
            frameSamples: 16,
            hopSamples: 16,
            hiddenSize: 32,
            intermediateSize: 64,
            maxOutputTokens: 2
        )
        let strictProjector = try EncoderFreeAudioProjector(strictCfg)
        #expect(throws: BasaltError.self) {
            _ = try strictProjector(MLXArray.zeros([1, 2, 16]))
        }
        #expect(throws: BasaltError.self) {
            _ = try strictProjector(MLXArray.zeros([1, 48]))
        }
    }

    @Test("interleaveWithTextEmbeddings preserves exact prefix, audio, and suffix slices across 3D and 2D offsets")
    func multimodalInterleavingExactOffsets() throws {
        let cfg = RawAudioProjectionConfiguration(
            sampleRate: 16_000,
            frameSamples: 16,
            hopSamples: 16,
            hiddenSize: 24,
            intermediateSize: 48
        )
        let projector = try withRandomState(MLXRandom.RandomState(seed: 81630)) {
            try EncoderFreeAudioProjector(cfg)
        }
        let pcm = withRandomState(MLXRandom.RandomState(seed: 81631)) {
            MLXRandom.normal([2, 48], dtype: .float32)
        }
        let audioTokens = try projector(pcm)
        let textEmbeddings = withRandomState(MLXRandom.RandomState(seed: 81632)) {
            MLXRandom.normal([2, 5, 24], dtype: .float32)
        }
        eval(audioTokens, textEmbeddings)
        #expect(audioTokens.shape == [2, 3, 24])

        for offset in [0, 2, 5] {
            let merged = try projector.interleaveWithTextEmbeddings(
                textEmbeddings: textEmbeddings,
                audioTokens: audioTokens,
                insertOffset: offset
            )
            eval(merged)
            #expect(merged.shape == [2, 8, 24])
            if offset > 0 {
                #expect(RawAudioTestHelpers.maxAbsDiff(
                    merged[0..., 0 ..< offset, 0...],
                    textEmbeddings[0..., 0 ..< offset, 0...]
                ) == 0)
            }
            #expect(RawAudioTestHelpers.maxAbsDiff(merged[0..., offset ..< (offset + 3), 0...], audioTokens) == 0)
            if offset < 5 {
                #expect(RawAudioTestHelpers.maxAbsDiff(
                    merged[0..., (offset + 3)..., 0...],
                    textEmbeddings[0..., offset..., 0...]
                ) == 0)
            }
        }

        let merged2D = try projector.interleaveWithTextEmbeddings(
            textEmbeddings: textEmbeddings[0],
            audioTokens: audioTokens[0].asType(.float16),
            insertOffset: 2
        )
        eval(merged2D)
        #expect(merged2D.shape == [8, 24])
        #expect(merged2D.dtype == textEmbeddings.dtype)
        #expect(RawAudioTestHelpers.maxAbsDiff(merged2D[0 ..< 2, 0...], textEmbeddings[0, 0 ..< 2, 0...]) == 0)
        #expect(RawAudioTestHelpers.maxAbsDiff(merged2D[2 ..< 5, 0...], audioTokens[0].asType(.float16)) == 0)
        #expect(RawAudioTestHelpers.maxAbsDiff(merged2D[5..., 0...], textEmbeddings[0, 2..., 0...]) == 0)
    }
}

extension EncoderFreeAudioProjectorTests {
    @Test("interleaveWithTextEmbeddings rejects out-of-bounds offsets and shape or rank mismatches")
    func multimodalInterleavingValidationErrors() throws {
        let cfg = RawAudioProjectionConfiguration(
            sampleRate: 16_000,
            frameSamples: 16,
            hopSamples: 16,
            hiddenSize: 24,
            intermediateSize: 48
        )
        let projector = try EncoderFreeAudioProjector(cfg)
        let textEmbeddings = MLXArray.zeros([2, 5, 24], dtype: .float32)
        let audioTokens = MLXArray.zeros([2, 3, 24], dtype: .float32)

        #expect(throws: BasaltError.self) {
            _ = try projector.interleaveWithTextEmbeddings(textEmbeddings: textEmbeddings, audioTokens: audioTokens, insertOffset: -1)
        }
        #expect(throws: BasaltError.self) {
            _ = try projector.interleaveWithTextEmbeddings(textEmbeddings: textEmbeddings, audioTokens: audioTokens, insertOffset: 6)
        }
        #expect(throws: BasaltError.self) {
            _ = try projector.interleaveWithTextEmbeddings(textEmbeddings: textEmbeddings[0 ..< 1], audioTokens: audioTokens, insertOffset: 1)
        }
        #expect(throws: BasaltError.self) {
            _ = try projector.interleaveWithTextEmbeddings(textEmbeddings: MLXArray.zeros([2, 5, 16]), audioTokens: audioTokens, insertOffset: 1)
        }
        #expect(throws: BasaltError.self) {
            _ = try projector.interleaveWithTextEmbeddings(textEmbeddings: textEmbeddings[0], audioTokens: audioTokens, insertOffset: 1)
        }

        let overlappingCfg = RawAudioProjectionConfiguration(
            sampleRate: 16_000,
            frameSamples: 524_288,
            hopSamples: 1,
            hiddenSize: 16,
            intermediateSize: 32,
            maxOutputTokens: 4096
        )
        #expect(throws: BasaltError.self) {
            _ = try RawAudioProjectionCore.planChunks(sampleCount: 528_383, config: overlappingCfg)
        }
        let cappedProjector = try EncoderFreeAudioProjector(
            RawAudioProjectionConfiguration(
                sampleRate: 16_000,
                frameSamples: 16,
                hopSamples: 16,
                hiddenSize: 24,
                intermediateSize: 48,
                maxOutputTokens: 2
            )
        )
        #expect(throws: BasaltError.self) {
            _ = try cappedProjector.projectFrames(MLXArray.zeros([1, 3, 16]))
        }
        #expect(throws: BasaltError.self) {
            _ = try cappedProjector.projectFrames(MLXArray.zeros([3, 16]))
        }
    }
}
