import Foundation
import Testing
@testable import BasaltCore

@Suite("GGUF K-quant encoders, GGUFWriterCore v3 round-trip, and ik_llama.cpp block decoders (#1752)")
struct GGUFKQuantAndIKTests {
    static func syntheticWeights(count: Int) -> [Float] {
        (0 ..< count).map { i in
            let wave = sin(Float(i) * 0.173) * 1.4 + cos(Float(i) * 0.041) * 0.6
            return i % 29 == 0 ? wave * 2.5 : wave
        }
    }

    static func snrDB(original: [Float], decoded: [Float]) -> Double {
        var signal = 0.0
        var noise = 0.0
        for (a, b) in zip(original, decoded) {
            signal += Double(a) * Double(a)
            let diff = Double(a) - Double(b)
            noise += diff * diff
        }
        if noise == 0 { return 100.0 }
        return 10.0 * log10(signal / noise)
    }

    static func writeU16LE(_ value: UInt16, into out: inout [UInt8], at offset: Int) {
        let le = value.littleEndian
        out[offset] = UInt8(truncatingIfNeeded: le)
        out[offset + 1] = UInt8(truncatingIfNeeded: le >> 8)
    }

    static func writeU32LE(_ value: UInt32, into out: inout [UInt8], at offset: Int) {
        let le = value.littleEndian
        out[offset] = UInt8(truncatingIfNeeded: le)
        out[offset + 1] = UInt8(truncatingIfNeeded: le >> 8)
        out[offset + 2] = UInt8(truncatingIfNeeded: le >> 16)
        out[offset + 3] = UInt8(truncatingIfNeeded: le >> 24)
    }

    @Test("K-quant block encoders emit exact byte sizes and finite high-SNR round-trips against GGUFDequant")
    func kQuantRoundTrips() throws {
        let weights = Self.syntheticWeights(count: 512)
        let cases: [(GGMLType, Int, Double)] = [
            (.q8_0, 16 * 34, 38.0),
            (.q4K, 2 * 144, 18.0),
            (.q5K, 2 * 176, 24.0),
            (.q6K, 2 * 210, 28.0),
            (.iq4XS, 2 * 136, 15.0),
        ]
        for (type, expectedBytes, minSNR) in cases {
            let encoded = try GGUFKQuantEncoderCore.encode(weights, as: type)
            #expect(encoded.count == expectedBytes, "\(type.name) byte size")
            let decoded = GGUFDequant.floats(encoded, type: type, count: weights.count)
            #expect(decoded.count == weights.count)
            let decodedFinite = decoded.allSatisfy(\.isFinite)
            #expect(decodedFinite, "\(type.name) must decode finite values")
            let snr = Self.snrDB(original: weights, decoded: decoded)
            #expect(snr >= minSNR, "\(type.name) SNR \(snr) dB < \(minSNR) dB")
        }
    }

    @Test("All-zero blocks encode and decode to exact zeros for every K-quant format")
    func zeroBlockRoundTrips() throws {
        let zeros = [Float](repeating: 0, count: 256)
        for type in [GGMLType.q8_0, .q4K, .q5K, .q6K, .iq4XS] {
            let encoded = try GGUFKQuantEncoderCore.encode(zeros, as: type)
            let decoded = GGUFDequant.floats(encoded, type: type, count: 256)
            #expect(decoded.allSatisfy { $0 == 0 }, "\(type.name) zero block")
        }
    }

    @Test("GGUFKQuantProfile maps Q4_K_M and Q5_K_M sensitive tensors to Q6_K")
    func kQuantProfileMapping() {
        #expect(GGUFKQuantProfile.q4_K_M.tensorType(forName: "blk.0.attn_q.weight") == .q4K)
        #expect(GGUFKQuantProfile.q4_K_M.tensorType(forName: "blk.0.attn_v.weight") == .q6K)
        #expect(GGUFKQuantProfile.q4_K_M.tensorType(forName: "blk.0.ffn_down.weight") == .q6K)
        #expect(GGUFKQuantProfile.q4_K_M.tensorType(forName: "token_embd.weight") == .q6K)
        #expect(GGUFKQuantProfile.q5_K_M.tensorType(forName: "blk.0.attn_k.weight") == .q5K)
        #expect(GGUFKQuantProfile.q5_K_M.tensorType(forName: "output.weight") == .q6K)
        #expect(GGUFKQuantProfile.iq4_XS.tensorType(forName: "blk.0.attn_v.weight") == .iq4XS)
    }

    @Test("Encoders reject misaligned counts, non-finite inputs, and unsupported types")
    func encoderValidation() {
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeQ8_0([1, 2, 3]) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeQ4_K([Float](repeating: 1, count: 128)) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeQ5_K([Float](repeating: .nan, count: 256)) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeQ6_K([Float](repeating: .infinity, count: 256)) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeIQ4_XS([Float](repeating: 0, count: 32)) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encode([Float](repeating: 0, count: 256), as: .q2K) }
    }

    @Test("GGUFWriterCore emits aligned GGUF v3 files readable by GGUFFile and GGUFHeaderInfo")
    func writerRoundTrip() throws {
        let weights = Self.syntheticWeights(count: 256)
        let q4k = try GGUFKQuantEncoderCore.encodeQ4_K(weights)
        let q8 = try GGUFKQuantEncoderCore.encodeQ8_0(Array(weights.prefix(64)))
        let bytes = try GGUFWriterCore.encode(
            metadata: [
                ("general.architecture", .string("qwen35")),
                ("general.name", .string("unit-test")),
                ("test.flag", .bool(true)),
                ("test.int", .int(-42)),
                ("test.float", .float(3.25)),
                ("test.arr", .array([.uint(1), .uint(2)])),
            ],
            tensors: [
                GGUFWriterTensor(name: "w.q4k", type: .q4K, dims: [256, 1], payload: q4k),
                GGUFWriterTensor(name: "w.q8", type: .q8_0, dims: [32, 2], payload: q8),
            ],
            alignment: 64
        )
        let header = try GGUFHeaderInfo.parse(from: bytes, fileSize: Int64(bytes.count))
        #expect(header.version == 3)
        #expect(header.alignment == 64)
        #expect(header.dataStartOffset % 64 == 0)
        #expect(header.tensors.count == 2)
        let url = FileManager.default.temporaryDirectory.appending(path: "gguf-writer-\(UUID().uuidString).gguf")
        try bytes.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try GGUFFile(url: url)
        let t0 = try #require(file.tensor("w.q4k"))
        let t1 = try #require(file.tensor("w.q8"))
        #expect(t0.offset % 64 == 0 && t1.offset % 64 == 0)
        #expect(file.floats(t0) == GGUFDequant.floats(q4k, type: .q4K, count: 256))
        #expect(file.floats(t1) == GGUFDequant.floats(q8, type: .q8_0, count: 64))
    }

    @Test("GGUFWriterCore rejects invalid alignment, duplicate tensors, mismatched payloads, and empty arrays")
    func writerRejections() throws {
        #expect(throws: BasaltError.self) { _ = try GGUFWriterCore(alignment: 30) }
        var writer = try GGUFWriterCore(alignment: 32)
        #expect(throws: BasaltError.self) { try writer.setMetadata("general.alignment", .uint(64)) }
        #expect(throws: BasaltError.self) { try writer.setMetadata("bad.arr", .array([])) }
        let q8 = try GGUFKQuantEncoderCore.encodeQ8_0([Float](repeating: 0, count: 32))
        try writer.appendTensor(GGUFWriterTensor(name: "dup", type: .q8_0, dims: [32], payload: q8))
        #expect(throws: BasaltError.self) {
            try writer.appendTensor(GGUFWriterTensor(name: "dup", type: .q8_0, dims: [32], payload: q8))
        }
        #expect(throws: BasaltError.self) {
            try writer.appendTensor(GGUFWriterTensor(name: "bad", type: .q8_0, dims: [32], payload: Data([1, 2, 3])))
        }
    }

    @Test("K-quant encoders reject extreme values that overflow Float16 scales without trapping")
    func extremeScaleOverflowRejections() {
        var extreme = [Float](repeating: 0, count: 256)
        extreme[0] = -1e9
        extreme[1] = 1e9
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeQ8_0(extreme) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeQ4_K(extreme) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeQ5_K(extreme) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeQ6_K(extreme) }
        #expect(throws: BasaltError.self) { _ = try GGUFKQuantEncoderCore.encodeIQ4_XS(extreme) }
    }
}

extension GGUFKQuantAndIKTests {
    @Test("Q8_1 (36B/32) decodes scale, quantized values, and stored sum")
    func decodeQ8_1Reference() throws {
        var block = [UInt8](repeating: 0, count: GGUFIKLlamaDecoderCore.q8_1BlockBytes)
        Self.writeU16LE(Float16(0.5).bitPattern, into: &block, at: 0)
        Self.writeU16LE(Float16(2.5).bitPattern, into: &block, at: 2)
        for j in 0 ..< 32 { block[4 + j] = UInt8(bitPattern: Int8(j - 16)) }
        let result = try GGUFIKLlamaDecoderCore.decodeQ8_1WithBlockSums(block.span.bytes, count: 32)
        #expect(result.sums == [2.5])
        #expect(result.values.count == 32)
        #expect(result.values == (0 ..< 32).map { 0.5 * Float($0 - 16) })
    }

    @Test("Q8_K (292B/256) decodes float32 scale, int8 values, and 16 int16 block sums")
    func decodeQ8_KReference() throws {
        var block = [UInt8](repeating: 0, count: GGUFIKLlamaDecoderCore.q8_KBlockBytes)
        Self.writeU32LE(Float(0.25).bitPattern, into: &block, at: 0)
        for j in 0 ..< 256 { block[4 + j] = UInt8(bitPattern: Int8((j % 17) - 8)) }
        for s in 0 ..< 16 { Self.writeU16LE(UInt16(bitPattern: Int16(s - 4)), into: &block, at: 260 + 2 * s) }
        let result = try GGUFIKLlamaDecoderCore.decodeQ8_KWithBlockSums(block.span.bytes, count: 256)
        #expect(result.values.count == 256)
        #expect(result.values[0] == -2.0 && result.values[8] == 0.0 && result.values[16] == 2.0)
        #expect(result.blockSums == (0 ..< 16).map { Int16($0 - 4) })
    }

    @Test("I2_S decodes Microsoft BitNet ternary 128-block (0=-1, 1=0, 2=+1) with trailing float32 scale")
    func decodeI2_SReference() throws {
        var raw = [UInt8](repeating: 0, count: GGUFIKLlamaDecoderCore.i2_STensorBytes(elementCount: 128))
        raw[0] = (0 << 6) | (1 << 4) | (2 << 2) | 3
        raw[5] = (2 << 6) | (1 << 4) | (1 << 2) | 0
        Self.writeU32LE(Float(1.5).bitPattern, into: &raw, at: 32)
        let values = try GGUFIKLlamaDecoderCore.decodeI2_S(raw.span.bytes, count: 128)
        #expect(values[0] == -1.5 && values[32] == 0.0 && values[64] == 1.5 && values[96] == 0.0)
        #expect(values[5] == 1.5 && values[37] == 0.0 && values[69] == 0.0 && values[101] == -1.5)

        var allZeros = [UInt8](repeating: 0x55, count: 36)
        Self.writeU32LE(Float(2.0).bitPattern, into: &allZeros, at: 32)
        let zeroDecoded = try GGUFIKLlamaDecoderCore.decodeI2_S(allZeros.span.bytes, count: 128)
        #expect(zeroDecoded.allSatisfy { $0 == 0.0 })

        var allNeg = [UInt8](repeating: 0x00, count: 36)
        Self.writeU32LE(Float(2.0).bitPattern, into: &allNeg, at: 32)
        #expect(try GGUFIKLlamaDecoderCore.decodeI2_S(allNeg.span.bytes, count: 128).allSatisfy { $0 == -2.0 })

        var allPos = [UInt8](repeating: 0xAA, count: 36)
        Self.writeU32LE(Float(2.0).bitPattern, into: &allPos, at: 32)
        #expect(try GGUFIKLlamaDecoderCore.decodeI2_S(allPos.span.bytes, count: 128).allSatisfy { $0 == 2.0 })
    }

    @Test("IQ1_BN (16B/64) decodes exact base-3 ternary digits and trailing float16 scale")
    func decodeIQ1_BNReference() throws {
        var raw = [UInt8](repeating: 121, count: GGUFIKLlamaDecoderCore.iq1_BNBlockBytes)
        raw[0] = 2 + 1 * 3 + 0 * 9 + 2 * 27 + 1 * 81
        raw[12] = 0 + 2 * 3 + 1 * 9 + 2 * 27
        raw[13] = 0xAA
        Self.writeU16LE(Float16(2.0).bitPattern, into: &raw, at: 14)
        let values = try GGUFIKLlamaDecoderCore.decodeIQ1_BN16B(raw.span.bytes, count: 64)
        #expect(Array(values[0 ..< 5]) == [2.0, 0.0, -2.0, 2.0, 0.0])
        #expect(Array(values[60 ..< 64]) == [-2.0, 2.0, 0.0, 2.0])
    }

    @Test("IQ2_BN (18B/64) decodes 2-bit centered values identically to q2_0")
    func decodeIQ2_BNReference() throws {
        var raw = [UInt8](repeating: 0, count: GGUFIKLlamaDecoderCore.iq2_BNBlockBytes)
        Self.writeU16LE(Float16(0.5).bitPattern, into: &raw, at: 0)
        for j in 0 ..< 16 { raw[2 + j] = UInt8((j * 29 + 7) & 0xFF) }
        let values = try GGUFIKLlamaDecoderCore.decodeIQ2_BN18B(raw.span.bytes, count: 64)
        let q2 = GGUFDequant.floats(raw.span.bytes, type: .q2_0, count: 64)
        #expect(values == q2)
    }

    @Test("IQ4_K (144B/256) decodes ggmlValuesIQ4NL with 6-bit sub-block scales and extra sign bits")
    func decodeIQ4_KReference() throws {
        var raw = [UInt8](repeating: 0, count: GGUFIKLlamaDecoderCore.iq4_K144BBlockBytes)
        Self.writeU16LE(Float16(1.0).bitPattern, into: &raw, at: 0)
        Self.writeU16LE(0b0000_0000_0000_0010, into: &raw, at: 2)
        raw[4] = 0b00_00_10_10
        raw[8] = 0x42
        raw[16] = 0xF0
        let values = try GGUFIKLlamaDecoderCore.decodeIQ4_K144B(raw.span.bytes, count: 256)
        let s0 = Float((2 | (2 << 4)) - 32)
        let s1 = -Float((4 | (2 << 4)) - 32)
        #expect(values[0] == s0 * Float(ggmlValuesIQ4NL[0]))
        #expect(values[16] == s1 * Float(ggmlValuesIQ4NL[15]))
        let valuesFinite = values.allSatisfy(\.isFinite)
        #expect(valuesFinite)
    }

    @Test("All ik_llama.cpp decoders reject truncated buffers and invalid counts")
    func ikDecoderRejections() {
        let short = [UInt8](repeating: 0, count: 4)
        #expect(throws: BasaltError.self) { _ = try GGUFIKLlamaDecoderCore.decodeQ8_1(short.span.bytes, count: 32) }
        #expect(throws: BasaltError.self) { _ = try GGUFIKLlamaDecoderCore.decodeQ8_K(short.span.bytes, count: 256) }
        #expect(throws: BasaltError.self) { _ = try GGUFIKLlamaDecoderCore.decodeI2_S(short.span.bytes, count: 128) }
        #expect(throws: BasaltError.self) { _ = try GGUFIKLlamaDecoderCore.decodeIQ1_BN16B(short.span.bytes, count: 64) }
        #expect(throws: BasaltError.self) { _ = try GGUFIKLlamaDecoderCore.decodeIQ2_BN18B(short.span.bytes, count: 64) }
        #expect(throws: BasaltError.self) { _ = try GGUFIKLlamaDecoderCore.decodeIQ4_K144B(short.span.bytes, count: 256) }
        #expect(throws: BasaltError.self) { _ = try GGUFIKLlamaDecoderCore.decodeI2_S(short.span.bytes, count: 100) }
        #expect(GGUFIKLlamaDecoderCore.i2_STensorBytes(elementCount: 100) == -1)
    }
}
