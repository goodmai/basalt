import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("TFQ6 multi-block, SwitchGLU, and RHT DC-spike parity")
struct TFQ6ParityExtensionTests {
    @Test("Multi-block bfloat16 TFQ6 matmul (splitK, non-128, M=1/5/16/65) and SwitchGLU top-8 parity")
    func multiBlockAndSwitchGLUParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let shapes: [(Int, Int)] = [(2560, 2560), (2560, 9216), (300, 500)]
        for (sIdx, (rows, cols)) in shapes.enumerated() {
            let w = (MLXRandom.normal([rows, cols], key: MLXRandom.key(UInt64(7 + sIdx * 100))) * Float(0.05)).asType(.bfloat16)
            for rx2 in [4, 6, 8] {
                let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: false, polishSteps: 1)
                let lin = TFQ6Linear.fromEncoded(enc, useA8: false)
                let wRef = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32)
                eval(wRef)
                for m in [1, 5, 16, 65] {
                    let x = MLXRandom.normal([m, cols], key: MLXRandom.key(UInt64(1000 + sIdx * 100 + rx2 * 10 + m))).asType(.bfloat16)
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
        let (g, gRef) = try buildTestSwitch(experts: experts, dim: dim, r2: 4, seedBase: 100)
        let (u, uRef) = try buildTestSwitch(experts: experts, dim: dim, r2: 4, seedBase: 200)
        let (d, dRef) = try buildTestSwitch(experts: experts, dim: dim, r2: 4, seedBase: 300)
        for swLin in [g, u, d] {
            guard case .value(let placeholder)? = swLin.parameters()["weight"] else {
                Issue.record("Expected placeholder weight tensor on TFQ6SwitchLinear")
                return
            }
            #expect(placeholder.size == 1 && placeholder.dtype == .float16)
        }
        let sw = SwitchGLU(inputDims: dim, hiddenDims: dim, numExperts: experts)
        sw.update(modules: .unflattened([("gate_proj", g), ("up_proj", u), ("down_proj", d)]))
        let ref = SwitchGLU(inputDims: dim, hiddenDims: dim, numExperts: experts)
        ref.update(modules: .unflattened([
            ("gate_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: gRef)),
            ("up_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: uRef)),
            ("down_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: dRef)),
        ]))
        let x = MLXRandom.normal([1, 2, dim], key: MLXRandom.key(77))
        let inds = MLXArray((0 ..< (2 * topK)).map { UInt32($0 % experts) }, [1, 2, topK])
        let yTFQ = sw(x, inds)
        let yRef = ref(x, inds)
        eval(yTFQ, yRef)
        #expect(yTFQ.shape == yRef.shape)
        let denom = sqrt(sum(yRef * yRef).item(Float.self)) + 1e-6
        let relErr = sqrt(sum((yTFQ - yRef) * (yTFQ - yRef)).item(Float.self)) / denom
        #expect(relErr < 2e-2, "SwitchGLU TFQ6 relErr \(relErr)")
    }

    private func buildTestSwitch(experts: Int, dim: Int, r2: Int, seedBase: UInt64) throws -> (TFQ6SwitchLinear, MLXArray) {
        var allW: [MLXArray] = [], allS: [MLXArray] = [], allRef: [MLXArray] = []
        var allSU: [MLXArray] = [], allSV: [MLXArray] = []
        for e in 0 ..< experts {
            let w = MLXRandom.normal([dim, dim], key: MLXRandom.key(seedBase + UInt64(e))) * Float(0.05)
            let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: r2, equilibrate: false, polishSteps: 0)
            let lin = TFQ6Linear.fromEncoded(enc)
            allW.append(enc.words)
            allS.append(enc.scales)
            if let su = enc.su { allSU.append(su) }
            if let sv = enc.sv { allSV.append(sv) }
            allRef.append(TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32))
        }
        let hasSU = allSU.count == experts
        let hasSV = allSV.count == experts
        let p = TFQ6LayerParams(
            padded: .init(dim, dim), orig: .init(dim, dim), fixedRateX2: r2,
            flags: .init(hasSU: hasSU, hasSV: hasSV, useA8: false)
        )
        let buf = TFQ6SwitchBuffers(
            words: stacked(allW, axis: 0).reshaped(-1),
            scales: stacked(allS, axis: 0).reshaped(-1),
            rates: MLXArray([UInt8](repeating: UInt8(r2), count: experts)),
            su: hasSU ? stacked(allSU, axis: 0).reshaped(-1) : nil,
            sv: hasSV ? stacked(allSV, axis: 0).reshaped(-1) : nil,
            params: p
        )
        return (TFQ6SwitchLinear(buffers: buf, expertCount: experts), stacked(allRef, axis: 0))
    }

    @Test("RHT sign randomization eliminates 2D-FWHT DC spike on biased weights")
    func rhtEliminatesDCSpike() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let w = MLXRandom.normal([128, 128], key: MLXRandom.key(99)) * Float(0.014) + Float(0.002)
        eval(w)
        let wHost = w.asArray(Float.self)
        let sig = wHost.reduce(0.0) { $0 + Double($1) * Double($1) }
        for (rx2, minSNR, minGain) in [(8, 18.5, 3.0), (12, 27.0, 8.0)] {
            let encNo = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: false, polishSteps: 1, randomizeSigns: false)
            let encRHT = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: false, polishSteps: 1, randomizeSigns: true)
            let lin = TFQ6Linear.fromEncoded(encRHT)
            let dec = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32)
            eval(dec)
            let decHost = dec.asArray(Float.self)
            let err = zip(wHost, decHost).reduce(0.0) { $0 + Double($1.0 - $1.1) * Double($1.0 - $1.1) }
            let snr = 10.0 * log10(sig / max(err, 1e-18))
            #expect(snr > minSNR, "RHT SNR \(snr) <= \(minSNR) at r2=\(rx2) (no-RHT was \(encNo.snrDB))")
            #expect(encRHT.snrDB > encNo.snrDB + Float(minGain), "RHT should strongly beat unrandomized FWHT2D at r2=\(rx2)")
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
                let x = MLXRandom.normal([m, 128], key: MLXRandom.key(UInt64(900 + m))); eval(x)
                let yGPU = lin(x); let yRef = matmul(x, dec.T); eval(yGPU, yRef)
                let denom = sqrt(sum(yRef * yRef).item(Float.self)) + 1e-6
                let relErr = sqrt(sum((yGPU - yRef) * (yGPU - yRef)).item(Float.self)) / denom
                #expect(relErr < 1e-2, "RHT matmul relErr \(relErr) at r2=\(rx2) M=\(m)")
            }
        }
    }
}
