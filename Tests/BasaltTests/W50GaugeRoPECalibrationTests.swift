import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("GaugeRoPE calibration keeps Qwen3.5 text state across chunk boundaries", .serialized)
struct W50GaugeRoPECalibrationTests {
    @Test(arguments: [false, true])
    func calibrateTwoChunks(vision: Bool) throws {
        let model: any LanguageModel = if vision {
            try TinyModel.makeQwen35VLMUntied()
        } else {
            try TinyModel.make(.qwen35)
        }
        let count = GaugeRoPECalibration.chunk + 17
        let tokens = (0 ..< count).map { ($0 * 37 + 11) % 200 }
        let layout = GaugeRoPELayout(
            rotaryDims: 4, ropeBase: 100_000, calibrationTokens: count, carrierRank: 1, codeRank: 16)
        let codecs = try GaugeRoPECalibration.codecs(model: model, tokens: tokens, layout: layout)
        try #require(codecs.keys.sorted() == [1, 3])
        let reference = GaugeRoPEKVCache.replacingFullAttention(try model.newCache(parameters: nil), layout: layout)
        let ids = MLXArray(tokens.map(Int32.init)).reshaped(1, -1)
        let first = model(LMInput.Text(tokens: ids[0..., ..<512]), cache: reference, state: nil)
        if vision { try #require(first.state != nil) }
        eval(reference)
        let last = model(LMInput.Text(tokens: ids[0..., 512...]), cache: reference, state: first.state)
        eval(last.logits, reference)
        for (index, codec) in codecs {
            let cache = try #require(reference[index] as? GaugeRoPEKVCache)
            let expected = try #require(cache.codec)
            #expect(cache.offset == count)
            #expect(arrayEqual(codec.mean, expected.mean).item(Bool.self))
            #expect(arrayEqual(codec.encoder, expected.encoder).item(Bool.self))
            #expect(arrayEqual(codec.decoder, expected.decoder).item(Bool.self))
        }
    }
}
