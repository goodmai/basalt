import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("TFQ6 fused MoE unequal SINQ parity (#228)")
struct TFQ6FusedMoEParityTests {
    @Test("H4 (#228): fusedMoE matches dequantized SwitchGLU reference with unequal SINQ SU and differing rates")
    func fusedMoESINQUnequalSUParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (experts, dim, topK) = (4, 128, 2)
        let (g, gRef) = try makeEquilibratedSwitch(experts: experts, dim: dim, r2: 4, suScale: 0.7, seedBase: 100)
        let (u, uRef) = try makeEquilibratedSwitch(experts: experts, dim: dim, r2: 6, suScale: 1.5, seedBase: 200)
        let (d, dRef) = try makeEquilibratedSwitch(experts: experts, dim: dim, r2: 4, suScale: 1.0, seedBase: 300)
        #expect(!TFQ6MetalKernels.canUseSharedFusedGateUp(gate: g.switchBuffers, up: u.switchBuffers))
        let x = MLXRandom.normal([1, 3, dim], key: MLXRandom.key(42)).asType(.float16)
        let inds = MLXArray([0, 2, 1, 3, 2, 0] as [UInt32], [1, 3, topK])
        let rw = MLXArray([0.6, 0.4, 0.3, 0.7, 0.5, 0.5] as [Float], [1, 3, topK])
        let yFused = TFQ6MetalKernels.fusedMoE(x: x, expertInds: inds, routerWeights: rw, gate: g.switchBuffers, up: u.switchBuffers, down: d.switchBuffers)
        let refGLU = SwitchGLU(inputDims: dim, hiddenDims: dim, numExperts: experts)
        refGLU.update(modules: .unflattened([
            ("gate_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: gRef)),
            ("up_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: uRef)),
            ("down_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: dRef)),
        ]))
        let yRef = (refGLU(x.asType(.float32), inds) * rw.expandedDimensions(axis: -1)).sum(axis: -2)
        eval(yFused, yRef)
        let yF = yFused.asType(.float32).reshaped(yRef.shape)
        let denom = sqrt(sum(yRef * yRef).item(Float.self)) + 1e-6
        let relErr = sqrt(sum((yF - yRef) * (yF - yRef)).item(Float.self)) / denom
        #expect(relErr < 3e-2, "fusedMoE unequal SINQ SU/rate relErr \(relErr)")
    }

    private func makeEquilibratedSwitch(experts: Int, dim: Int, r2: Int, suScale: Float, seedBase: UInt64) throws -> (TFQ6SwitchLinear, MLXArray) {
        var allW = [MLXArray](), allS = [MLXArray](), allSU = [MLXArray](), allSV = [MLXArray](), allRef = [MLXArray]()
        for e in 0 ..< experts {
            let colScale = MLXArray((0 ..< dim).map { Float(0.5 + suScale * (Float($0 + e) / Float(dim))) }).reshaped([1, dim])
            let w = (MLXRandom.normal([dim, dim], key: MLXRandom.key(seedBase + UInt64(e))) * Float(0.05) * colScale).asType(.float16)
            let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: r2, equilibrate: true, polishSteps: 1)
            let lin = TFQ6Linear.fromEncoded(enc)
            allW.append(enc.words); allS.append(enc.scales)
            allSU.append(try #require(enc.su)); allSV.append(try #require(enc.sv))
            allRef.append(TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32))
        }
        let p = TFQ6LayerParams(padded: .init(dim, dim), orig: .init(dim, dim), fixedRateX2: r2, flags: .init(hasSU: true, hasSV: true, useA8: false))
        let buf = TFQ6SwitchBuffers(
            words: stacked(allW, axis: 0).reshaped(-1), scales: stacked(allS, axis: 0).reshaped(-1),
            rates: MLXArray([UInt8](repeating: UInt8(r2), count: experts)),
            su: stacked(allSU, axis: 0).reshaped(-1), sv: stacked(allSV, axis: 0).reshaped(-1), params: p
        )
        return (TFQ6SwitchLinear(buffers: buf, expertCount: experts), stacked(allRef, axis: 0))
    }
}
