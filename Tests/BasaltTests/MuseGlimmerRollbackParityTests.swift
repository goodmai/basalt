@testable import BasaltInference
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Muse Glimmer speculative SWA partition boundaries", .serialized)
struct MuseGlimmerRollbackParityTests {
    @Test("Rollback preserves decode partitions without shrinking the allocation", arguments: [false, true])
    func retainedCapacity(session: Bool) throws {
        let cache = MuseGlimmerSWACache(window: 2048)
        let prefix = MLXArray.zeros([1, 2, 255, 64])
        let block = MLXArray.zeros([1, 2, 8, 64])
        _ = cache.update(keys: prefix, values: prefix)
        _ = cache.update(keys: prefix, values: prefix)
        if session { try #require(cache.beginVerify(maxTokens: 8)) }
        let grown = try #require(cache.appendForDecode(keys: block, values: block))
        #expect(grown.keys.dim(2) == 768)
        if session {
            try #require(cache.commitVerify(retaining: 1))
        } else {
            try #require(cache.trim(7) == 7)
        }
        let token = MLXArray.zeros([1, 2, 1, 64])
        let first = try #require(cache.appendForDecode(keys: token, values: token))
        #expect(first.keys.dim(2) == 768)
        #expect(first.positions.splitKeyCount == 512)
        let next = try #require(cache.appendForDecode(keys: token, values: token))
        #expect(next.positions.splitKeyCount == 768)
        #expect(cache.splitKeyCount(at: 2047) == 2048)
        #expect(cache.splitKeyCount(at: 2048) == 2064)
        #expect(cache.splitKeyCount(at: Int.max) == 2064)
    }

    @Test("SWA attention after draft rejection is bit-exact across the 512-token boundary", arguments: [1, 8])
    func attentionAfterTrim(rows: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        model.train(false)
        let attention = try #require(model.model.layers.first?.selfAttention)
        try #require(attention.isSliding && attention.slidingWindow == 16)
        let solo = MuseGlimmerSWACache(window: 2048)
        let draft = MuseGlimmerSWACache(window: 2048)
        let v = Self.prefixValues()
        let k = MLXArray.zeros(v.shape, dtype: v.dtype)
        for cache in [solo, draft] {
            for span in [0 ..< 183, 183 ..< 439, 439 ..< 510] {
                _ = cache.update(keys: k[0..., 0..., span, 0...], values: v[0..., 0..., span, 0...])
            }
        }
        let accepted = Self.attend(attention, cache: solo, rows: 1)
        let verification = Self.attend(attention, cache: draft, rows: 8)
        eval(accepted, verification)
        try #require(draft.trim(7) == 7)
        let expected = Self.attend(attention, cache: solo, rows: 1)
        let actual = Self.attend(attention, cache: draft, rows: rows)
        let ref = MLXFast.scaledDotProductAttention(
            queries: MLXArray.zeros([1, 32, 1, 64]), keys: k[0..., 0..., 496..., 0...].asType(.float32),
            values: v[0..., 0..., 496..., 0...].asType(.float32), scale: attention.scale, mask: .none
        )
        eval(expected, actual, ref)
        #expect(solo.fastDecodeHits == 2 && draft.fastDecodeHits == 2)
        #expect(abs(expected.asType(.float32) - ref).max().item(Float.self) <= 0x1p-13)
        #expect(abs(expected - actual[0..., 0..., 0 ..< 1, 0...]).max().item(Float.self) == 0)
    }

    private static func prefixValues() -> MLXArray {
        var trace = Array(repeating: Float(0), count: 512)
        trace[496] = 0.25
        trace[497] = 0x1p-10
        trace[503] = 2
        trace[504] = -2
        trace[508] = 0x1p-25
        let scalar = MLXArray(trace, [1, 1, trace.count, 1])
        return (scalar * MLXArray.ones([1, 2, 1, 64])).asType(.bfloat16)
    }

    private static func attend(_ layer: MuseGlimmerTextAttention, cache: MuseGlimmerSWACache, rows: Int) -> MLXArray {
        let kv = MLXArray.zeros([1, 2, rows, 64], dtype: .bfloat16)
        let context = MuseGlimmerLayerStepContext(
            mask: .none, cache: cache, positions: MLXArray(Int32(0)), probe: nil, useCompiled: true, standardCausalMask: true
        )
        return MuseGlimmerParityAttention.attendCompiledStep(
            attention: layer, queries: MLXArray.zeros([1, 32, rows, 64], dtype: .bfloat16), keys: kv, values: kv, context: context
        )
    }
}
