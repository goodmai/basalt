import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("TFQ6 format, Zig conformance parity, and Metal kernel parity")
struct TFQ6ConformanceTests {
    @Test("All 12 half-bit rates match exact Zig tfq6_format.zig schedule and bounds")
    func rateTableAndBounds() throws {
        #expect(TFQ6RateSpec.allSpecs.count == 12)
        for rx2 in 1 ... 12 {
            let spec = try TFQ6RateSpec.spec(forRateX2: rx2)
            #expect(spec.totalWords == 4 * rx2)
            #expect(spec.coarseBits == (rx2.isMultiple(of: 2) ? 4 + (rx2 >= 4 ? 4 : 0) : (rx2 == 1 ? 2 : 6)))
            let rngSeed = UInt64(rx2) &* 0x9E37_79B9_7F4A_7C15
            let symMask = UInt32((1 << spec.coarseBits) - 1)
            let coarse = (0 ..< 64).map { UInt32(truncatingIfNeeded: (rngSeed &+ UInt64($0) &* 1_315_423_911) >> 17) & symMask }
            let fine: [UInt8]? = spec.fineBits > 0
                ? (0 ..< 256).map { UInt8(($0 * 37 + rx2 * 13) & ((1 << spec.fineBits) - 1)) }
                : nil
            let words = try TFQ6ReferenceMath.packTile(coarseSymbols: coarse, fineValues: fine, rateX2: rx2)
            #expect(words.count == spec.totalWords)
            #expect(try TFQ6ReferenceMath.decodeTileStatesSequential(words[...], rateX2: rx2)
                == (try TFQ6ReferenceMath.decodeTileStates32Lane(words[...], rateX2: rx2)))
            let i8 = try TFQ6ReferenceMath.decodeTileInt8(words[...], rateX2: rx2)
            #expect(i8.count == 256 && i8.allSatisfy { $0 >= -125 && $0 <= 125 })
        }
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6RateSpec.spec(forRateX2: 0) }
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6RateSpec.spec(forRateX2: 13) }
    }

    private static func makeWireTestInput(name: String) -> TFQ6ShardTensorInput {
        TFQ6ShardTensorInput(
            name: name,
            geometry: .init(rows: 128, cols: 128, origRows: 120, origCols: 112),
            encoding: (rateX2: 6, a8Hadamard: true, snrDB: 17.5),
            payload: .init(
                scales: [Float16(0.5).bitPattern],
                su: [UInt16](repeating: Float16(1.0).bitPattern, count: 128),
                sv: [UInt16](repeating: Float16(1.0).bitPattern, count: 128),
                words: [UInt32](repeating: 0xA55A_3C3C, count: 64 * 24)
            )
        )
    }

    @Test("TFP6 wire shard encode, parse, XXH64 integrity, and fault rejection")
    func shardWireAndFaultChecks() throws {
        let input = Self.makeWireTestInput(name: "layer.0.q_proj")
        let data = try TFQ6ParsedShard.encodeShard(tensors: [input], headerFlags: TFQ6Constants.flagA8Hadamard)
        #expect(data.count % Int(TFQ6Constants.align16K) == 0)
        let parsed = try TFQ6ParsedShard.parse(data: data, verifyChecksums: true)
        #expect(parsed.metas.count == 1 && parsed.metas[0].name == "layer.0.q_proj")
        #expect(parsed.metas[0].effectiveOrigRows == 120 && parsed.metas[0].effectiveOrigCols == 112)
        #expect(parsed.metas[0].hasSU && parsed.metas[0].hasSV && parsed.metas[0].hasA8)
        var badMagic = data; badMagic[0] ^= 0xFF
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: badMagic) }
        var badChecksum = data; badChecksum[Int(parsed.header.offWeights)] ^= 0x01
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: badChecksum, verifyChecksums: true) }
        var badAlign = data; badAlign.append(0)
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: badAlign) }
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.encodeShard(tensors: [input, input]) }
        let other = Self.makeWireTestInput(name: "layer.0.k_proj")
        var rawDup = try TFQ6ParsedShard.encodeShard(tensors: [input, other])
        let secondNameOff = Int(TFQ6Constants.headerBytes + TFQ6Constants.metaBytes)
        rawDup.replaceSubrange(secondNameOff ..< (secondNameOff + 56), with: rawDup[TFQ6Constants.headerBytes ..< (TFQ6Constants.headerBytes + 56)])
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: rawDup) }
    }

    @Test("Metal TFQ6 encoder, dequant, fused GEMV A16/A8, and prefill GEMM match CPU reference across all 12 rates")
    func gpuParityAcrossAllRates() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let w = MLXRandom.normal([128, 128], key: MLXRandom.key(42)) * Float(0.05)
        eval(w)
        var prevEvenSNR: Float = -100
        var prevOddSNR: Float = -100
        for rx2 in 1 ... 12 {
            let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: rx2 == 6, polishSteps: 1)
            let lin = TFQ6Linear.fromEncoded(enc, useA8: false)
            let linA8 = TFQ6Linear.fromEncoded(enc, useA8: true)
            let refMat = TFQ6RefMatrix(
                words: enc.words.asArray(UInt32.self),
                scales: enc.scales.view(dtype: .uint16).asArray(UInt16.self),
                shape: .init(rows: 128, cols: 128, origRows: 128, origCols: 128),
                rowBlockRates: [rx2],
                equilibration: .init(
                    su: enc.su.map { $0.view(dtype: .uint16).asArray(UInt16.self) },
                    sv: enc.sv.map { $0.view(dtype: .uint16).asArray(UInt16.self) }
                )
            )
            let gpuDec = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32)
            eval(gpuDec)
            let maxDecErr = zip(try TFQ6ReferenceMath.dequantizeMatrixF32(refMat), gpuDec.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
            #expect(maxDecErr < 1e-4, "dequant mismatch at rate_x2=\(rx2): \(maxDecErr)")
            let x1 = MLXRandom.normal([1, 128], key: MLXRandom.key(UInt64(100 + rx2))); eval(x1)
            let x1Host = x1.asArray(Float.self)
            let y1GPU = lin(x1); let y1A8GPU = linA8(x1); eval(y1GPU, y1A8GPU)
            let maxGemvErr = zip(try TFQ6ReferenceMath.gemmA16Reference(x: x1Host, m: 1, matrix: refMat), y1GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
            #expect(maxGemvErr < 1e-3, "gemv A16 mismatch at rate_x2=\(rx2): \(maxGemvErr)")
            let maxA8Err = zip(try TFQ6ReferenceMath.gemmA8Reference(x: x1Host, m: 1, matrix: refMat), y1A8GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
            #expect(maxA8Err < 1e-3, "gemv A8 mismatch at rate_x2=\(rx2): \(maxA8Err)")
            if [3, 4, 6, 8].contains(rx2) {
                let x4 = MLXRandom.normal([4, 128], key: MLXRandom.key(UInt64(200 + rx2))); eval(x4)
                let y4GPU = lin(x4); eval(y4GPU)
                let maxGemmErr = zip(try TFQ6ReferenceMath.gemmA16Reference(x: x4.asArray(Float.self), m: 4, matrix: refMat), y4GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
                #expect(maxGemmErr < 1e-3, "gemm prefill mismatch at rate_x2=\(rx2): \(maxGemmErr)")
            }
            if [1, 2, 3, 4, 6, 8, 10, 12].contains(rx2) {
                let x16 = MLXRandom.normal([16, 128], key: MLXRandom.key(UInt64(300 + rx2))); eval(x16)
                let y16GPU = lin(x16); eval(y16GPU)
                let maxSgmmaErr = zip(try TFQ6ReferenceMath.gemmA16Reference(x: x16.asArray(Float.self), m: 16, matrix: refMat), y16GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
                #expect(maxSgmmaErr < 5e-3, "sgmma prefill M=16 mismatch at rate_x2=\(rx2): \(maxSgmmaErr)")
            }
            if (3 ... 10).contains(rx2) {
                if rx2.isMultiple(of: 2) {
                    #expect(enc.snrDB >= prevEvenSNR - 0.2, "even SNR regressed at rate_x2=\(rx2): \(enc.snrDB) vs \(prevEvenSNR)")
                    prevEvenSNR = enc.snrDB
                } else {
                    #expect(enc.snrDB >= prevOddSNR - 0.2, "odd SNR regressed at rate_x2=\(rx2): \(enc.snrDB) vs \(prevOddSNR)")
                    prevOddSNR = enc.snrDB
                }
            } else if rx2 == 11 {
                #expect(enc.snrDB >= 18.5, "low SNR at rate_x2=11: \(enc.snrDB)")
            } else if rx2 == 12 {
                #expect(enc.snrDB >= 23.0, "low SNR at rate_x2=12: \(enc.snrDB)")
            }
        }
    }
}
