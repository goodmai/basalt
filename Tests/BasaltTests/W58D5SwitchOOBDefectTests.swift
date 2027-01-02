import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W58 D5 switch and MoE expert-index bounds regressions", .serialized)
struct W58D5SwitchOOBDefectTests {
    private static func makeTFQ6SwitchBuffers(
        experts: Int,
        dim: Int = 128,
        rateX2: Int = 6,
        seed: UInt64
    ) throws -> TFQ6SwitchBuffers {
        let weight = MLXRandom.normal([experts, dim, dim], key: MLXRandom.key(seed)) * 0.25 + 0.1
        var allW: [MLXArray] = []
        var allS: [MLXArray] = []
        for e in 0 ..< experts {
            let enc = try TFQ6EncoderMetal.encodeMatrix(
                weight[e].asType(.float16), rateX2: rateX2, equilibrate: false, polishSteps: 1, randomizeSigns: false)
            allW.append(enc.words)
            allS.append(enc.scales)
        }
        let params = TFQ6LayerParams(
            padded: .init(dim, dim), orig: .init(dim, dim), fixedRateX2: rateX2, flags: .none)
        return TFQ6SwitchBuffers(
            words: stacked(allW, axis: 0).reshaped(-1),
            scales: stacked(allS, axis: 0).reshaped(-1),
            rates: MLXArray([UInt8](repeating: UInt8(rateX2), count: experts * (dim / 128))),
            su: nil, sv: nil, params: params)
    }

    @Test("QATSteSwitchLinear preserves monotone sortedIndices order with mixed low, high, and unsigned OOB sentinels")
    func qatSteSwitchLinearSortedMonotoneOOBParity() throws {
        let w0 = MLXArray([Float](repeating: 0.25, count: 16 * 32), [1, 16, 32])
        let w1 = MLXArray([Float](repeating: -0.35, count: 16 * 32), [1, 16, 32])
        let w3d = concatenated([w0, w1], axis: 0).asType(.bfloat16)
        let biasVals = [Float](repeating: 3.0, count: 16) + [Float](repeating: -7.0, count: 16)
        let bias = MLXArray(biasVals, [2, 16]).asType(.bfloat16)
        let sw = SwitchLinear(inputDims: 32, outputDims: 16, numExperts: 2, weight: w3d, bias: bias)
        let qSw = QuantizedSwitchLinear(sw, groupSize: 32, bits: 4, mode: .affine)
        let steSw = try #require(QATSteSwitchLinear(wrapping: qSw, maxExperts: 4))

        let xBase = MLXArray((0 ..< 32).map { Float(0.2 + 0.03 * Double($0)) }, [1, 1, 1, 32]).asType(.bfloat16)
        let x4 = concatenated([xBase, xBase * 1.2, xBase * 0.8, xBase * 1.5], axis: 1)
        let mixedSigned = MLXArray([Int32(-1), 0, 1, 2], [1, 4])
        let outSorted = steSw(x4, mixedSigned, sortedIndices: true).asType(.float32)
        let outUnsorted = steSw(x4, mixedSigned, sortedIndices: false).asType(.float32)
        eval(outSorted, outUnsorted)

        #expect(abs(outSorted[0, 0, 0, 0...]).max().item(Float.self) == 0)
        #expect(abs(outSorted[0, 3, 0, 0...]).max().item(Float.self) == 0)
        #expect(abs(outSorted[0, 1, 0, 0...] - outUnsorted[0, 1, 0, 0...]).max().item(Float.self) < 1e-4)
        #expect(abs(outSorted[0, 2, 0, 0...] - outUnsorted[0, 2, 0, 0...]).max().item(Float.self) < 1e-4)
        #expect(abs(outSorted[0, 1, 0, 0...]).max().item(Float.self) > 1.0)
        #expect(abs(outSorted[0, 2, 0, 0...]).max().item(Float.self) > 1.0)
        #expect(abs(outSorted[0, 1, 0, 0...] - outSorted[0, 2, 0, 0...]).max().item(Float.self) > 1.0)

        let x3 = concatenated([xBase, xBase * 1.1, xBase * 0.9], axis: 1)
        let unsignedSorted = MLXArray([UInt64(0), 1, UInt64.max], [1, 3])
        let uSorted = steSw(x3, unsignedSorted, sortedIndices: true).asType(.float32)
        let uUnsorted = steSw(x3, unsignedSorted, sortedIndices: false).asType(.float32)
        eval(uSorted, uUnsorted)

        #expect(abs(uSorted[0, 0, 0, 0...] - uUnsorted[0, 0, 0, 0...]).max().item(Float.self) < 1e-4)
        #expect(abs(uSorted[0, 1, 0, 0...] - uUnsorted[0, 1, 0, 0...]).max().item(Float.self) < 1e-4)
        #expect(abs(uSorted[0, 2, 0, 0...]).max().item(Float.self) == 0)
    }

    @Test("LAMQRowTrellis05Bit CPU reference matches Metal on valid, ordinary OOB, sentinel, and wide int64/uint64 high IDs")
    func lamqRowTrellis05CPUAndWideIDParity() throws {
        let lut = LAMQRowTrellis05Bit.defaultLUT(seed: 29)
        let wRtr = MLXRandom.normal([2, 8, 64], key: MLXRandom.key(561)) * 0.5 + 0.2
        let (codes, scales) = try LAMQRowTrellis05Bit.quantize(wRtr, lut: lut)
        let xRtr = MLXRandom.normal([1, 64], key: MLXRandom.key(562)) + 0.5
        let params = RTR05MatvecParams(outFeatures: 8, sharedInput: true)
        let wideI64 = MLXArray([Int64(0), Int64(1) << 32, -1])
        let wideU64 = MLXArray([UInt64(1), UInt64(1) << 32])
        let mixedIDs = MLXArray([Int32(0), 1, 99, -1])

        let (cpuMixed, cpuRef, cpuWideI, cpuWideU) = try Device.withDefaultDevice(.cpu) {
            let m = try LAMQRowTrellis05Bit.matvec(xRotated: xRtr, codes: codes, scales: scales, lut: lut, expertIDs: mixedIDs, params: params)
            let r = try LAMQRowTrellis05Bit.matvec(xRotated: xRtr, codes: codes, scales: scales, lut: lut, expertIDs: MLXArray([UInt32(0), 1]), params: params)
            let wi = try LAMQRowTrellis05Bit.matvec(xRotated: xRtr, codes: codes, scales: scales, lut: lut, expertIDs: wideI64, params: params)
            let wu = try LAMQRowTrellis05Bit.matvec(xRotated: xRtr, codes: codes, scales: scales, lut: lut, expertIDs: wideU64, params: params)
            eval(m, r, wi, wu)
            return (m, r, wi, wu)
        }

        #expect(abs(cpuRef[0]).max().item(Float.self) > 1e-2)
        #expect(abs(cpuMixed[0] - cpuRef[0]).max().item(Float.self) < 1e-5)
        #expect(abs(cpuMixed[1] - cpuRef[1]).max().item(Float.self) < 1e-5)
        #expect(abs(cpuMixed[2]).max().item(Float.self) == 0 && abs(cpuMixed[3]).max().item(Float.self) == 0)
        #expect(abs(cpuWideI[0] - cpuRef[0]).max().item(Float.self) < 1e-5)
        #expect(abs(cpuWideI[1]).max().item(Float.self) == 0 && abs(cpuWideI[2]).max().item(Float.self) == 0)
        #expect(abs(cpuWideU[0] - cpuRef[1]).max().item(Float.self) < 1e-5 && abs(cpuWideU[1]).max().item(Float.self) == 0)

        if Device.defaultDevice() == .gpu {
            let gpuMixed = try LAMQRowTrellis05Bit.matvec(xRotated: xRtr, codes: codes, scales: scales, lut: lut, expertIDs: mixedIDs, params: params)
            let gpuWide = try LAMQRowTrellis05Bit.matvec(xRotated: xRtr, codes: codes, scales: scales, lut: lut, expertIDs: wideI64, params: params)
            eval(gpuMixed, gpuWide)
            #expect(abs(gpuMixed[0] - cpuRef[0]).max().item(Float.self) < 1e-3 && abs(gpuMixed[1] - cpuRef[1]).max().item(Float.self) < 1e-3)
            #expect(abs(gpuMixed[2]).max().item(Float.self) == 0 && abs(gpuMixed[3]).max().item(Float.self) == 0)
            #expect(abs(gpuWide[0] - cpuRef[0]).max().item(Float.self) < 1e-3 && abs(gpuWide[1]).max().item(Float.self) == 0)
        }
    }

    @Test("TFQ6MetalKernels switchLinear and fusedMoE map wide int64/uint64 high IDs to sentinel instead of wrapping to expert 0")
    func tfq6WideExpertIDNoWrapRegression() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let gBuf = try Self.makeTFQ6SwitchBuffers(experts: 2, seed: 571)
        let uBuf = try Self.makeTFQ6SwitchBuffers(experts: 2, seed: 572)
        let dBuf = try Self.makeTFQ6SwitchBuffers(experts: 2, seed: 573)
        let x = (MLXRandom.normal([1, 128], key: MLXRandom.key(574)) + 0.5).asType(.float16)
        let wideZeroAlias = Int64(1) << 32
        let wideUnsignedAlias = UInt64(1) << 32

        let swRef = TFQ6MetalKernels.switchLinear(x: x, expertInds: MLXArray([Int32(0)], [1, 1]), buffers: gBuf)
        let swWideI = TFQ6MetalKernels.switchLinear(x: x, expertInds: MLXArray([Int64(0), wideZeroAlias], [1, 2]), buffers: gBuf)
        let swWideU = TFQ6MetalKernels.switchLinear(x: x, expertInds: MLXArray([UInt64(0), wideUnsignedAlias], [1, 2]), buffers: gBuf)
        let moeRef = TFQ6MetalKernels.fusedMoE(
            x: x, expertInds: MLXArray([Int32(0)], [1, 1]), routerWeights: MLXArray([Float(1.0)], [1, 1]),
            gate: gBuf, up: uBuf, down: dBuf)
        let moeWide = TFQ6MetalKernels.fusedMoE(
            x: x, expertInds: MLXArray([Int64(0), wideZeroAlias], [1, 2]), routerWeights: MLXArray([Float(1.0), 1.0], [1, 2]),
            gate: gBuf, up: uBuf, down: dBuf)
        eval(swRef, swWideI, swWideU, moeRef, moeWide)

        #expect(abs(swRef[0, 0].asType(.float32)).max().item(Float.self) > 1e-2)
        #expect(abs(swWideI[0, 0].asType(.float32) - swRef[0, 0].asType(.float32)).max().item(Float.self) < 1e-4)
        #expect(abs(swWideI[0, 1].asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(swWideU[0, 0].asType(.float32) - swRef[0, 0].asType(.float32)).max().item(Float.self) < 1e-4)
        #expect(abs(swWideU[0, 1].asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(moeWide.asType(.float32) - moeRef.asType(.float32)).max().item(Float.self) < 1e-3)
    }
}
