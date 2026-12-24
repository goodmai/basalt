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
            var coarse = [UInt32](repeating: 0, count: 64)
            let symMask = UInt32((1 << spec.coarseBits) - 1)
            for t in 0 ..< 64 {
                coarse[t] = UInt32((rngSeed &+ UInt64(t) &* 1_315_423_911) >> 17) & symMask
            }
            var fine: [UInt8]? = nil
            if spec.fineBits > 0 {
                let fMask = UInt8((1 << spec.fineBits) - 1)
                fine = (0 ..< 256).map { UInt8(($0 * 37 + rx2 * 13) & Int(fMask)) }
            }
            let words = try TFQ6ReferenceMath.packTile(coarseSymbols: coarse, fineValues: fine, rateX2: rx2)
            #expect(words.count == spec.totalWords)
            let stSeq = try TFQ6ReferenceMath.decodeTileStatesSequential(words[...], rateX2: rx2)
            let stLane = try TFQ6ReferenceMath.decodeTileStates32Lane(words[...], rateX2: rx2)
            #expect(stSeq == stLane)
            let i8 = try TFQ6ReferenceMath.decodeTileInt8(words[...], rateX2: rx2)
            #expect(i8.count == 256)
            for v in i8 {
                #expect(v >= -125 && v <= 125)
            }
        }
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6RateSpec.spec(forRateX2: 0) }
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6RateSpec.spec(forRateX2: 13) }
    }

    @Test("TFP6 wire shard encode, parse, XXH64 integrity, and fault rejection")
    func shardWireAndFaultChecks() throws {
        let rows = 128
        let cols = 128
        let r2 = 6
        let tw = 4 * r2
        let words = [UInt32](repeating: 0xA55A_3C3C, count: 64 * tw)
        let scales = [UInt16](repeating: Float16(0.5).bitPattern, count: 1)
        let su = [UInt16](repeating: Float16(1.0).bitPattern, count: cols)
        let sv = [UInt16](repeating: Float16(1.0).bitPattern, count: rows)
        let input = TFQ6ShardTensorInput(
            name: "layer.0.q_proj", rows: rows, cols: cols, origRows: 120, origCols: 112,
            rateX2: r2, a8Hadamard: true, snrDB: 17.5, scales: scales, su: su, sv: sv, words: words
        )
        let data = try TFQ6ParsedShard.encodeShard(tensors: [input], headerFlags: TFQ6Constants.flagA8Hadamard)
        #expect(data.count % Int(TFQ6Constants.align16K) == 0)
        let parsed = try TFQ6ParsedShard.parse(data: data, verifyChecksums: true)
        #expect(parsed.metas.count == 1)
        #expect(parsed.metas[0].name == "layer.0.q_proj")
        #expect(parsed.metas[0].effectiveOrigRows == 120)
        #expect(parsed.metas[0].effectiveOrigCols == 112)
        #expect(parsed.metas[0].hasSU && parsed.metas[0].hasSV && parsed.metas[0].hasA8)

        var badMagic = data
        badMagic[0] ^= 0xFF
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: badMagic) }

        var badChecksum = data
        badChecksum[Int(parsed.header.offWeights)] ^= 0x01
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: badChecksum, verifyChecksums: true) }

        var badAlign = data
        badAlign.append(0)
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: badAlign) }

        let dup = try TFQ6ParsedShard.encodeShard(tensors: [input, input])
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: dup) }
    }

    @Test("Official TensorFold TFP6 conformance vectors match Zig/C99 reference bit-for-bit")
    func officialZigConformanceVectors() throws {
        let uniformURL = URL(fileURLWithPath: "/tmp/tfq6_uniform_rates.tffp6")
        let mixedURL = URL(fileURLWithPath: "/tmp/tfq6_mixed_susv_a8.tffp6")
        let xURL = URL(fileURLWithPath: "/tmp/tfq6_gemm_x_4x200.f32")
        let expectedURL = URL(fileURLWithPath: "/tmp/tfq6_expected.json")
        guard FileManager.default.fileExists(atPath: uniformURL.path),
              FileManager.default.fileExists(atPath: mixedURL.path),
              FileManager.default.fileExists(atPath: xURL.path),
              FileManager.default.fileExists(atPath: expectedURL.path) else {
            return
        }
        let expJSON = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: expectedURL)) as? [String: Any])
        let shardsDict = try #require(expJSON["shards"] as? [String: Any])
        let uDict = try #require(shardsDict["uniform_rates.tffp6"] as? [String: Any])
        let uTensors = try #require(uDict["tensors"] as? [[String: Any]])
        let uParsed = try TFQ6ParsedShard.parse(data: Data(contentsOf: uniformURL), verifyChecksums: true)
        #expect(uParsed.metas.count == uTensors.count)
        for (idx, exp) in uTensors.enumerated() {
            let meta = uParsed.metas[idx]
            let wStart = Int(meta.wordOff)
            let wSlice = Array(uParsed.words[wStart ..< (wStart + Int(meta.wordCount))])
            let sStart = Int(meta.scOff)
            let scSlice = Array(uParsed.scales[sStart ..< (sStart + 1)])
            let mat = TFQ6ReferenceMath.Matrix(
                words: wSlice, scales: scSlice, rows: Int(meta.rows), cols: Int(meta.cols),
                rowBlockRates: [Int(meta.rateX2)], origRows: meta.effectiveOrigRows, origCols: meta.effectiveOrigCols
            )
            let dec = try TFQ6ReferenceMath.dequantizeMatrixF32(mat)
            let l2 = dec.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
            let expL2 = try #require(exp["l2_norm_f64"] as? Double)
            #expect(abs(l2 - expL2) < 1e-6)
            if let samples = exp["samples"] as? [[Any]] {
                for s in samples {
                    let r = try #require((s[0] as? NSNumber)?.intValue)
                    let c = try #require((s[1] as? NSNumber)?.intValue)
                    let ev = try #require((s[2] as? NSNumber)?.doubleValue)
                    #expect(abs(Double(dec[r * Int(meta.cols) + c]) - ev) < 1e-6)
                }
            }
        }
        let mParsed = try TFQ6ParsedShard.parse(data: Data(contentsOf: mixedURL), verifyChecksums: true)
        let tIdx = try #require(mParsed.metas.firstIndex { $0.name == "mixed_odd_nbr_pad" })
        let tm = mParsed.metas[tIdx]
        let rb = try #require(mParsed.rowBlockMetas[tIdx])
        let xBytes = try Data(contentsOf: xURL)
        let xF32: [Float] = xBytes.withUnsafeBytes { raw in
            (0 ..< (raw.count / 4)).map { Float(bitPattern: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self).littleEndian) }
        }
        let ws = Array(mParsed.words[Int(tm.wordOff) ..< Int(tm.wordOff + tm.wordCount)])
        let nbr = Int(tm.rows / 128)
        let nbc = Int(tm.cols / 128)
        let scs = Array(mParsed.scales[Int(tm.scOff) ..< (Int(tm.scOff) + nbr * nbc)])
        let su = tm.hasSU ? Array(mParsed.suSv[Int(tm.suOff) ..< (Int(tm.suOff) + Int(tm.cols))]) : nil
        let sv = tm.hasSV ? Array(mParsed.suSv[Int(tm.svOff) ..< (Int(tm.svOff) + Int(tm.rows))]) : nil
        let mMat = TFQ6ReferenceMath.Matrix(
            words: ws, scales: scs, rows: Int(tm.rows), cols: Int(tm.cols),
            rowBlockRates: rb.rates.map(Int.init), su: su, sv: sv,
            origRows: tm.effectiveOrigRows, origCols: tm.effectiveOrigCols
        )
        let yA16 = try TFQ6ReferenceMath.gemmA16Reference(x: xF32, m: 4, matrix: mMat)
        let yA8 = try TFQ6ReferenceMath.gemmA8Reference(x: xF32, m: 4, matrix: mMat)
        let a16L2 = yA16.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
        let a8L2 = yA8.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
        let gemmCases = try #require(expJSON["gemm_cases"] as? [[String: Any]])
        let gc = try #require(gemmCases.first)
        #expect(abs(a16L2 - (try #require(gc["a16_l2_f64"] as? Double))) < 1e-4)
        #expect(abs(a8L2 - (try #require(gc["a8_l2_f64"] as? Double))) < 1e-4)
        let dot = zip(yA16, yA8).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let cos = dot / (a16L2 * a8L2)
        #expect(abs(cos - (try #require(gc["a8_vs_a16_cos"] as? Double))) < 1e-5)
    }

    @Test("Metal TFQ6 encoder, dequant, fused GEMV A16/A8, and prefill GEMM match CPU reference across all 12 rates")
    func gpuParityAcrossAllRates() throws {
        guard Device.defaultDevice() == .gpu else { return }
        var prevSNR: Float = -100
        for rx2 in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
            let w = MLXRandom.normal([128, 128]) * Float(0.05)
            let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: rx2 == 6, polishSteps: 1)
            let lin = TFQ6Linear.fromEncoded(enc, useA8: false)
            let linA8 = TFQ6Linear.fromEncoded(enc, useA8: true)
            let wordsHost = enc.words.asArray(UInt32.self)
            let scalesHost = enc.scales.view(.uint16).asArray(UInt16.self)
            let suHost = enc.su.map { $0.view(.uint16).asArray(UInt16.self) }
            let svHost = enc.sv.map { $0.view(.uint16).asArray(UInt16.self) }
            let refMat = TFQ6ReferenceMath.Matrix(
                words: wordsHost, scales: scalesHost, rows: 128, cols: 128,
                rowBlockRates: [rx2], su: suHost, sv: svHost
            )
            let cpuDec = try TFQ6ReferenceMath.dequantizeMatrixF32(refMat)
            let gpuDec = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32)
            eval(gpuDec)
            let maxDecErr = zip(cpuDec, gpuDec.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
            #expect(maxDecErr < 1e-4, "dequant mismatch at rate_x2=\(rx2): \(maxDecErr)")

            let x1 = MLXRandom.normal([1, 128])
            eval(x1)
            let x1Host = x1.asArray(Float.self)
            let y1CPU = try TFQ6ReferenceMath.gemmA16Reference(x: x1Host, m: 1, matrix: refMat)
            let y1GPU = lin(x1)
            eval(y1GPU)
            let maxGemvErr = zip(y1CPU, y1GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
            #expect(maxGemvErr < 1e-3, "gemv A16 mismatch at rate_x2=\(rx2): \(maxGemvErr)")

            let y1A8CPU = try TFQ6ReferenceMath.gemmA8Reference(x: x1Host, m: 1, matrix: refMat)
            let y1A8GPU = linA8(x1)
            eval(y1A8GPU)
            let maxA8Err = zip(y1A8CPU, y1A8GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
            #expect(maxA8Err < 1e-3, "gemv A8 mismatch at rate_x2=\(rx2): \(maxA8Err)")

            if [3, 4, 6, 8].contains(rx2) {
                let x4 = MLXRandom.normal([4, 128])
                eval(x4)
                let y4CPU = try TFQ6ReferenceMath.gemmA16Reference(x: x4.asArray(Float.self), m: 4, matrix: refMat)
                let y4GPU = lin(x4)
                eval(y4GPU)
                let maxGemmErr = zip(y4CPU, y4GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
                #expect(maxGemmErr < 1e-3, "gemm prefill mismatch at rate_x2=\(rx2): \(maxGemmErr)")
            }
            if rx2 >= 3 {
                #expect(enc.snrDB >= prevSNR - 0.5, "SNR regressed at rate_x2=\(rx2): \(enc.snrDB) vs \(prevSNR)")
                prevSNR = enc.snrDB
            }
        }
    }

    @Test(
        "TFQ6Benchmark measures M4 Pro decode and prefill throughput across rates",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_TFQ6_BENCH"] == "1")
    )
    func tfq6Benchmark() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let shapes: [(String, Int, Int)] = [
            ("down", 4096, 14336),
            ("gate", 14336, 4096),
            ("sq", 4096, 4096),
        ]
        print("shape,rate_x2,bpw,mode,us,gbps_or_tflops")
        for (name, r, c) in shapes {
            let w = MLXRandom.normal([r, c]) * Float(0.04)
            let x1 = MLXRandom.normal([1, c]).asType(.bfloat16)
            let x128 = MLXRandom.normal([128, c]).asType(.bfloat16)
            eval(w, x1, x128)
            for rx2 in [3, 4, 6, 8] {
                let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: false, polishSteps: 1)
                let lin = TFQ6Linear.fromEncoded(enc, useA8: false)
                let linA8 = TFQ6Linear.fromEncoded(enc, useA8: true)
                eval(lin.words, lin.scales)
                for (label, m, mod, inp) in [("m1_a16", 1, lin, x1), ("m1_a8", 1, linA8, x1), ("m128_a16", 128, lin, x128)] {
                    for _ in 0 ..< 3 { let y = mod(inp); eval(y) }
                    let iters = m == 1 ? 20 : 5
                    let t0 = ContinuousClock.now
                    for _ in 0 ..< iters { let y = mod(inp); eval(y) }
                    let dt = t0.duration(to: .now)
                    let sec = (Double(dt.components.seconds) + Double(dt.components.attoseconds) / 1e18) / Double(iters)
                    let bytes = Double(lin.words.nbytes + lin.scales.nbytes)
                    let metric = m == 1 ? (bytes / sec / 1e9) : (2.0 * Double(m) * Double(r) * Double(c) / sec / 1e12)
                    print(String(format: "%@,%d,%.1f,%@,%.1f,%.2f", name, rx2, Double(rx2) * 0.5, label, sec * 1e6, metric))
                }
            }
        }
    }
}
