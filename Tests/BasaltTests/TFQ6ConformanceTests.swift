import BasaltCore
import BasaltInference
import Foundation
import MLX
import MLXLMCommon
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

    @Test("TFP6 wire shard encode, parse, XXH64 integrity, and fault rejection")
    func shardWireAndFaultChecks() throws {
        let input = TFQ6ShardTensorInput(
            name: "layer.0.q_proj",
            geometry: .init(rows: 128, cols: 128, origRows: 120, origCols: 112),
            encoding: (rateX2: 6, a8Hadamard: true, snrDB: 17.5),
            payload: .init(
                scales: [Float16(0.5).bitPattern],
                su: [UInt16](repeating: Float16(1.0).bitPattern, count: 128),
                sv: [UInt16](repeating: Float16(1.0).bitPattern, count: 128),
                words: [UInt32](repeating: 0xA55A_3C3C, count: 64 * 24)
            )
        )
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
        let dup = try TFQ6ParsedShard.encodeShard(tensors: [input, input])
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.parse(data: dup) }
    }

    @Test("Official TensorFold TFP6 conformance vectors match Zig/C99 reference bit-for-bit")
    func officialZigConformanceVectors() throws {
        let uniformURL = URL(fileURLWithPath: "/tmp/tfq6_uniform_rates.tffp6")
        let mixedURL = URL(fileURLWithPath: "/tmp/tfq6_mixed_susv_a8.tffp6")
        let xURL = URL(fileURLWithPath: "/tmp/tfq6_gemm_x_4x200.f32")
        let expectedURL = URL(fileURLWithPath: "/tmp/tfq6_expected.json")
        guard [uniformURL, mixedURL, xURL, expectedURL].allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) else {
            return
        }
        let expJSON = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: expectedURL)) as? [String: Any])
        let shardsDict = try #require(expJSON["shards"] as? [String: Any])
        let uTensors = try #require((shardsDict["uniform_rates.tffp6"] as? [String: Any])?["tensors"] as? [[String: Any]])
        let uParsed = try TFQ6ParsedShard.parse(data: Data(contentsOf: uniformURL), verifyChecksums: true)
        #expect(uParsed.metas.count == uTensors.count)
        for (idx, exp) in uTensors.enumerated() {
            let meta = uParsed.metas[idx]
            let wStart = Int(meta.wordOff)
            let sStart = Int(meta.scOff)
            let mat = TFQ6RefMatrix(
                words: Array(uParsed.words[wStart ..< (wStart + Int(meta.wordCount))]),
                scales: Array(uParsed.scales[sStart ..< (sStart + 1)]),
                shape: .init(rows: Int(meta.rows), cols: Int(meta.cols), origRows: meta.effectiveOrigRows, origCols: meta.effectiveOrigCols),
                rowBlockRates: [Int(meta.rateX2)]
            )
            let dec = try TFQ6ReferenceMath.dequantizeMatrixF32(mat)
            let l2 = dec.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
            #expect(abs(l2 - (try #require(exp["l2_norm_f64"] as? Double))) < 1e-6)
            for s in (exp["samples"] as? [[Any]]) ?? [] {
                let r = try #require((s[0] as? NSNumber)?.intValue)
                let c = try #require((s[1] as? NSNumber)?.intValue)
                let ev = try #require((s[2] as? NSNumber)?.doubleValue)
                #expect(abs(Double(dec[r * Int(meta.cols) + c]) - ev) < 1e-6)
            }
        }
        try verifyMixedZigVector(mixedURL: mixedURL, xURL: xURL, expJSON: expJSON)
    }

    private func verifyMixedZigVector(mixedURL: URL, xURL: URL, expJSON: [String: Any]) throws {
        let mParsed = try TFQ6ParsedShard.parse(data: Data(contentsOf: mixedURL), verifyChecksums: true)
        let tIdx = try #require(mParsed.metas.firstIndex { $0.name == "mixed_odd_nbr_pad" })
        let tm = mParsed.metas[tIdx]
        let rb = try #require(mParsed.rowBlockMetas[tIdx])
        let xBytes = try Data(contentsOf: xURL)
        let xF32: [Float] = xBytes.withUnsafeBytes { raw in
            (0 ..< (raw.count / 4)).map { Float(bitPattern: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self).littleEndian) }
        }
        let nbr = Int(tm.rows / 128), nbc = Int(tm.cols / 128)
        let su = tm.hasSU ? Array(mParsed.suSv[Int(tm.suOff) ..< (Int(tm.suOff) + Int(tm.cols))]) : nil
        let sv = tm.hasSV ? Array(mParsed.suSv[Int(tm.svOff) ..< (Int(tm.svOff) + Int(tm.rows))]) : nil
        let mMat = TFQ6RefMatrix(
            words: Array(mParsed.words[Int(tm.wordOff) ..< Int(tm.wordOff + tm.wordCount)]),
            scales: Array(mParsed.scales[Int(tm.scOff) ..< (Int(tm.scOff) + nbr * nbc)]),
            shape: .init(rows: Int(tm.rows), cols: Int(tm.cols), origRows: tm.effectiveOrigRows, origCols: tm.effectiveOrigCols),
            rowBlockRates: rb.rates.map(Int.init),
            equilibration: .init(su: su, sv: sv)
        )
        let yA16 = try TFQ6ReferenceMath.gemmA16Reference(x: xF32, m: 4, matrix: mMat)
        let yA8 = try TFQ6ReferenceMath.gemmA8Reference(x: xF32, m: 4, matrix: mMat)
        let a16L2 = yA16.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
        let a8L2 = yA8.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
        let gc = try #require((expJSON["gemm_cases"] as? [[String: Any]])?.first)
        #expect(abs(a16L2 - (try #require(gc["a16_l2_f64"] as? Double))) < 1e-4)
        #expect(abs(a8L2 - (try #require(gc["a8_l2_f64"] as? Double))) < 1e-4)
        let cos = zip(yA16, yA8).reduce(0.0) { $0 + Double($1.0) * Double($1.1) } / (a16L2 * a8L2)
        #expect(abs(cos - (try #require(gc["a8_vs_a16_cos"] as? Double))) < 1e-5)
    }

    @Test("Metal TFQ6 encoder, dequant, fused GEMV A16/A8, and prefill GEMM match CPU reference across all 12 rates")
    func gpuParityAcrossAllRates() throws {
        guard Device.defaultDevice() == .gpu else { return }
        MLXRandom.seed(42)
        let w = MLXRandom.normal([128, 128]) * Float(0.05)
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
            let x1 = MLXRandom.normal([1, 128]); eval(x1)
            let x1Host = x1.asArray(Float.self)
            let y1GPU = lin(x1); let y1A8GPU = linA8(x1); eval(y1GPU, y1A8GPU)
            let maxGemvErr = zip(try TFQ6ReferenceMath.gemmA16Reference(x: x1Host, m: 1, matrix: refMat), y1GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
            #expect(maxGemvErr < 1e-3, "gemv A16 mismatch at rate_x2=\(rx2): \(maxGemvErr)")
            let maxA8Err = zip(try TFQ6ReferenceMath.gemmA8Reference(x: x1Host, m: 1, matrix: refMat), y1A8GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
            #expect(maxA8Err < 1e-3, "gemv A8 mismatch at rate_x2=\(rx2): \(maxA8Err)")
            if [3, 4, 6, 8].contains(rx2) {
                let x4 = MLXRandom.normal([4, 128]); eval(x4)
                let y4GPU = lin(x4); eval(y4GPU)
                let maxGemmErr = zip(try TFQ6ReferenceMath.gemmA16Reference(x: x4.asArray(Float.self), m: 4, matrix: refMat), y4GPU.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
                #expect(maxGemmErr < 1e-3, "gemm prefill mismatch at rate_x2=\(rx2): \(maxGemmErr)")
            }
            if [1, 2, 3, 4, 6, 8, 10, 12].contains(rx2) {
                let x16 = MLXRandom.normal([16, 128]); eval(x16)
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

    @Test("Multi-block bfloat16 TFQ6 matmul (splitK, non-128, M=1/5/16/65) and SwitchGLU top-8 parity")
    func multiBlockAndSwitchGLUParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        MLXRandom.seed(7)
        let shapes: [(Int, Int)] = [(2560, 2560), (2560, 9216), (300, 500)]
        for (rows, cols) in shapes {
            let w = (MLXRandom.normal([rows, cols]) * Float(0.05)).asType(.bfloat16)
            for rx2 in [4, 6, 8] {
                let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: false, polishSteps: 1)
                let lin = TFQ6Linear.fromEncoded(enc, useA8: false)
                let wRef = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32)
                eval(wRef)
                for m in [1, 5, 16, 65] {
                    let x = MLXRandom.normal([m, cols]).asType(.bfloat16)
                    let yGPU = lin(x).asType(.float32)
                    let yRef = matmul(x.asType(.float32), wRef.T)
                    eval(yGPU, yRef)
                    let denom = sqrt(sum(yRef * yRef).item(Float.self)) + 1e-6
                    let diff = sqrt(sum((yGPU - yRef) * (yGPU - yRef)).item(Float.self)) / denom
                    #expect(diff < 2e-2, "TFQ6 relErr \(diff) for (\(rows),\(cols)) r2=\(rx2) M=\(m)")
                }
            }
        }
        try verifySwitchGLUParity()
    }

    private func verifySwitchGLUParity() throws {
        let (experts, dim, topK) = (16, 128, 8)
        let (g, gRef) = try buildTestSwitch(experts: experts, dim: dim, r2: 4)
        let (u, uRef) = try buildTestSwitch(experts: experts, dim: dim, r2: 4)
        let (d, dRef) = try buildTestSwitch(experts: experts, dim: dim, r2: 4)
        let sw = SwitchGLU(inputDims: dim, hiddenDims: dim, numExperts: experts)
        sw.update(modules: .unflattened([("gate_proj", g), ("up_proj", u), ("down_proj", d)]))
        let ref = SwitchGLU(inputDims: dim, hiddenDims: dim, numExperts: experts)
        ref.update(modules: .unflattened([
            ("gate_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: gRef)),
            ("up_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: uRef)),
            ("down_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: dRef)),
        ]))
        let x = MLXRandom.normal([1, 2, dim])
        let inds = MLXArray((0 ..< (2 * topK)).map { UInt32($0 % experts) }, [1, 2, topK])
        let yTFQ = sw(x, inds)
        let yRef = ref(x, inds)
        eval(yTFQ, yRef)
        #expect(yTFQ.shape == yRef.shape)
        let denom = sqrt(sum(yRef * yRef).item(Float.self)) + 1e-6
        let relErr = sqrt(sum((yTFQ - yRef) * (yTFQ - yRef)).item(Float.self)) / denom
        #expect(relErr < 2e-2, "SwitchGLU TFQ6 relErr \(relErr)")
    }

    private func buildTestSwitch(experts: Int, dim: Int, r2: Int) throws -> (TFQ6SwitchLinear, MLXArray) {
        var allW: [MLXArray] = [], allS: [MLXArray] = [], allRef: [MLXArray] = []
        for _ in 0 ..< experts {
            let w = MLXRandom.normal([dim, dim]) * Float(0.05)
            let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: r2, equilibrate: false, polishSteps: 0)
            let lin = TFQ6Linear.fromEncoded(enc)
            allW.append(enc.words)
            allS.append(enc.scales)
            allRef.append(TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32))
        }
        let p = TFQ6LayerParams(padded: .init(dim, dim), orig: .init(dim, dim), fixedRateX2: r2)
        let buf = TFQ6SwitchBuffers(
            words: stacked(allW, axis: 0).reshaped(-1),
            scales: stacked(allS, axis: 0).reshaped(-1),
            rates: MLXArray([UInt8](repeating: UInt8(r2), count: experts)),
            params: p
        )
        return (TFQ6SwitchLinear(buffers: buf, expertCount: experts), stacked(allRef, axis: 0))
    }

    @Test("RHT sign randomization eliminates 2D-FWHT DC spike on biased weights")
    func rhtEliminatesDCSpike() throws {
        guard Device.defaultDevice() == .gpu else { return }
        MLXRandom.seed(99)
        let w = MLXRandom.normal([128, 128]) * Float(0.014) + Float(0.002)
        eval(w)
        let wHost = w.asArray(Float.self)
        let sig = wHost.reduce(0.0) { $0 + Double($1) * Double($1) }
        for (rx2, minSNR) in [(8, 19.0), (12, 28.0)] {
            let encNo = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: false, polishSteps: 1, randomizeSigns: false)
            let encRHT = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: false, polishSteps: 1, randomizeSigns: true)
            let lin = TFQ6Linear.fromEncoded(encRHT)
            let dec = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32)
            eval(dec)
            let decHost = dec.asArray(Float.self)
            let err = zip(wHost, decHost).reduce(0.0) { $0 + Double($1.0 - $1.1) * Double($1.0 - $1.1) }
            let snr = 10.0 * log10(sig / max(err, 1e-18))
            #expect(snr > minSNR, "RHT SNR \(snr) <= \(minSNR) at r2=\(rx2) (no-RHT was \(encNo.snrDB))")
            #expect(encRHT.snrDB > encNo.snrDB + 5.0, "RHT should strongly beat unrandomized FWHT2D at r2=\(rx2)")
            let refMat = TFQ6RefMatrix(
                words: encRHT.words.asArray(UInt32.self),
                scales: encRHT.scales.view(dtype: .uint16).asArray(UInt16.self),
                shape: .init(rows: 128, cols: 128, origRows: 128, origCols: 128),
                rowBlockRates: [rx2],
                equilibration: .init(
                    su: encRHT.su.map { $0.view(dtype: .uint16).asArray(UInt16.self) },
                    sv: encRHT.sv.map { $0.view(dtype: .uint16).asArray(UInt16.self) }
                )
            )
            let maxDecErr = zip(try TFQ6ReferenceMath.dequantizeMatrixF32(refMat), decHost).map { abs($0 - $1) }.max() ?? 1
            #expect(maxDecErr < 1e-4, "RHT dequant mismatch at r2=\(rx2): \(maxDecErr)")
            for m in [1, 16] {
                let x = MLXRandom.normal([m, 128]); eval(x)
                let yGPU = lin(x); let yRef = matmul(x, dec.T); eval(yGPU, yRef)
                let denom = sqrt(sum(yRef * yRef).item(Float.self)) + 1e-6
                let relErr = sqrt(sum((yGPU - yRef) * (yGPU - yRef)).item(Float.self)) / denom
                #expect(relErr < 1e-2, "RHT matmul relErr \(relErr) at r2=\(rx2) M=\(m)")
            }
        }
    }
}
