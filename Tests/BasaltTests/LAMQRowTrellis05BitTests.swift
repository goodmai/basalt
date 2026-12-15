import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class RTR05TestLinear: Linear {
    let codes: MLXArray
    let scales: MLXArray
    let lut: MLXArray
    let signs: MLXArray
    let outFeatures: Int
    let inFeatures: Int

    init(weight: MLXArray, bias: MLXArray?, seed: UInt64) throws {
        self.outFeatures = weight.dim(0)
        self.inFeatures = weight.dim(1)
        self.signs = LAMQCodebooks.rhtSigns(length: inFeatures, seed: seed)
        let rotated = MACaQFusedKernels.blockHadamard(
            weight.asType(.float32), scaleVector: signs, blockSize: min(64, inFeatures), isInverse: false)
        self.lut = LAMQRowTrellis05Bit.defaultLUT(seed: seed)
        let (packed, rowScales) = try LAMQRowTrellis05Bit.quantize(rotated, lut: lut)
        self.codes = packed.reshaped([1, outFeatures, inFeatures / 64])
        self.scales = rowScales.reshaped([1, outFeatures])
        super.init(weight: packed, bias: bias)
        freeze()
        train(false)
    }

    func decodedDenseWeight() throws -> MLXArray {
        let rot = try LAMQRowTrellis05Bit.dequantize(
            codes: codes.reshaped([outFeatures, inFeatures / 64]),
            scales: scales.reshaped([outFeatures]),
            lut: lut,
            columns: inFeatures,
            dtype: .float32
        )
        return MACaQFusedKernels.blockHadamard(
            rot, scaleVector: signs, blockSize: min(64, inFeatures), isInverse: true)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let lead = Array(x.shape.dropLast())
        let tokens = x.size / inFeatures
        let xRot = MACaQFusedKernels.blockHadamard(
            x.asType(.float32), scaleVector: signs, blockSize: min(64, inFeatures), isInverse: false)
        let eids = MLXArray.zeros([tokens], dtype: .uint32)
        guard var y = try? LAMQRowTrellis05Bit.matvec(
            xRotated: xRot,
            codes: codes,
            scales: scales,
            lut: lut,
            expertIDs: eids,
            params: RTR05MatvecParams(outFeatures: outFeatures)
        ).reshaped(lead + [outFeatures]) else {
            preconditionFailure("rtr0p5 matvec failed in test layer")
        }
        if let bias {
            y = y + bias.asType(.float32)
        }
        return y.asType(x.dtype)
    }
}

@Suite("LAMQ 0.5 bpw rtr0p5 Codec, 16-Lane Half-Warp Metal GEMV & #228 Parity (#1396)", .serialized)
struct LAMQRowTrellis05BitTests {
    @Test("packRTR05 and unpackRTR05 round-trip exact 10-bit state paths across chunk widths",
          arguments: [64, 128, 256, 512])
    func packUnpackRoundTrip(columns: Int) throws {
        let rows = 5
        let pairs = columns / 2
        let raw = makeValidStates(rows: rows, pairs: pairs, seed: UInt64(columns))
        let codes = try LAMQRowTrellis05Bit.packRTR05(raw)
        #expect(codes.shape == [rows, columns / 64] && codes.dtype == .uint32)
        let decoded = try LAMQRowTrellis05Bit.unpackRTR05(codes, columns: columns)
        eval(raw, decoded)
        #expect(decoded.shape == [rows, pairs] && decoded.dtype == .uint16)
        #expect(decoded.asArray(UInt16.self) == raw.asArray(UInt16.self))
    }

    @Test("packRTR05 and unpackRTR05 reject invalid paths, nonzero initial states, and bad shapes")
    func packUnpackValidationErrors() throws {
        let valid = makeValidStates(rows: 2, pairs: 32, seed: 11)
        eval(valid)
        var badInitHost = valid.asArray(UInt16.self)
        badInitHost[0] = 2
        #expect(throws: BasaltError.self) {
            _ = try LAMQRowTrellis05Bit.packRTR05(MLXArray(badInitHost, [2, 32]))
        }

        var badPathHost = valid.asArray(UInt16.self)
        badPathHost[32 + 5] ^= 0b10
        #expect(throws: BasaltError.self) {
            _ = try LAMQRowTrellis05Bit.packRTR05(MLXArray(badPathHost, [2, 32]))
        }

        #expect(throws: BasaltError.self) {
            _ = try LAMQRowTrellis05Bit.packRTR05(MLXArray.zeros([2, 16], dtype: .uint16))
        }
        #expect(throws: BasaltError.self) {
            _ = try LAMQRowTrellis05Bit.packRTR05(MLXArray.zeros([2, 32], dtype: .float32))
        }
        #expect(throws: BasaltError.self) {
            _ = try LAMQRowTrellis05Bit.packRTR05(MLXArray([UInt16](repeating: 1024, count: 64), [2, 32]))
        }
        #expect(throws: BasaltError.self) {
            _ = try LAMQRowTrellis05Bit.unpackRTR05(MLXArray.zeros([2, 1], dtype: .uint32), columns: 96)
        }
        #expect(throws: BasaltError.self) {
            _ = try LAMQRowTrellis05Bit.unpackRTR05(MLXArray.zeros([2, 2], dtype: .uint32), columns: 64)
        }
    }

    @Test("16-lane half-warp Metal GEMV matches unpacked dense matmul across widths, tail rows, and sentinel slots",
          arguments: [(64, 1), (64, 7), (128, 17), (256, 65), (512, 19)])
    func metalGemvParityWithTailRowsAndSentinels(columns: Int, outFeatures: Int) throws {
        let numExperts = 4
        let lut = LAMQRowTrellis05Bit.defaultLUT(seed: UInt64(columns * 31 + outFeatures))
        let w = withRandomState(MLXRandom.RandomState(seed: UInt64(columns + outFeatures))) {
            MLXRandom.normal([numExperts, outFeatures, columns])
        }
        let (codes, scales) = try LAMQRowTrellis05Bit.quantize(w, lut: lut)
        let dense = try LAMQRowTrellis05Bit.dequantize(
            codes: codes, scales: scales, lut: lut, columns: columns, dtype: .float32)

        let expertIDs = MLXArray([UInt32(2), LAMQRowTrellis05Bit.sentinelExpertID, UInt32(0), UInt32(3), LAMQRowTrellis05Bit.sentinelExpertID, UInt32(1)])
        let xShared = withRandomState(MLXRandom.RandomState(seed: 701)) { MLXRandom.normal([1, columns]) }
        let yShared = try LAMQRowTrellis05Bit.matvec(
            xRotated: xShared, codes: codes, scales: scales, lut: lut,
            expertIDs: expertIDs, params: RTR05MatvecParams(outFeatures: outFeatures, sharedInput: true))
        let refShared = referenceMatvec(x: xShared, dense: dense, expertIDs: [2, LAMQRowTrellis05Bit.sentinelExpertID, 0, 3, LAMQRowTrellis05Bit.sentinelExpertID, 1], div: 6)
        eval(yShared, refShared)
        #expect(yShared.shape == [6, outFeatures] && yShared.dtype == .float32)
        #expect(maxAbsDiff(yShared, refShared) < 5e-3)

        let xBatched = withRandomState(MLXRandom.RandomState(seed: 809)) { MLXRandom.normal([3, columns]) }
        let yDiv2 = try LAMQRowTrellis05Bit.matvec(
            xRotated: xBatched, codes: codes, scales: scales, lut: lut,
            expertIDs: expertIDs, params: RTR05MatvecParams(outFeatures: outFeatures, xDiv: 2))
        let refDiv2 = referenceMatvec(x: xBatched, dense: dense, expertIDs: [2, LAMQRowTrellis05Bit.sentinelExpertID, 0, 3, LAMQRowTrellis05Bit.sentinelExpertID, 1], div: 2)
        eval(yDiv2, refDiv2)
        #expect(maxAbsDiff(yDiv2, refDiv2) < 5e-3)
    }

    @Test("DJ-12 small-buffer (< 8 elements) and CPU fallback parity for rtr0p5 GEMV")
    func dj12SmallBufferAndCPUFallbackParity() throws {
        let lut = LAMQRowTrellis05Bit.defaultLUT(seed: 12)
        let w = withRandomState(MLXRandom.RandomState(seed: 120)) { MLXRandom.normal([1, 1, 64]) }
        let (codes, scales) = try LAMQRowTrellis05Bit.quantize(w, lut: lut)
        #expect(codes.size == 1 && scales.size == 1)
        let x = withRandomState(MLXRandom.RandomState(seed: 121)) { MLXRandom.normal([1, 64]) }
        let eids = MLXArray([UInt32(0)])
        let params = RTR05MatvecParams(outFeatures: 1, sharedInput: true)

        let gpuOut = try LAMQRowTrellis05Bit.matvec(
            xRotated: x, codes: codes, scales: scales, lut: lut, expertIDs: eids, params: params)
        let cpuOut = try Device.withDefaultDevice(.cpu) {
            try LAMQRowTrellis05Bit.matvec(
                xRotated: x, codes: codes, scales: scales, lut: lut, expertIDs: eids, params: params)
        }
        eval(gpuOut, cpuOut)
        #expect(maxAbsDiff(gpuOut, cpuOut) < 1e-4)

        let emptyOut = try LAMQRowTrellis05Bit.matvec(
            xRotated: x, codes: codes, scales: scales, lut: lut,
            expertIDs: MLXArray([UInt32]()), params: params)
        #expect(emptyOut.shape == [0, 1] && emptyOut.dtype == .float32)
    }

    @Test("TinyModel(.qwen3Small) rtr0p5 Metal GEMV matches dequantized dense logits and greedy tokens (#228)")
    func tinyModelQwen3Parity() throws {
        let quantizedModel = try TinyModel.make(.qwen3Small)
        var refWeights: [String: (MLXArray, MLXArray?)] = [:]
        try swapLinears(in: quantizedModel) { path, linear in
            guard path != "lm_head", linear.weight.dim(1).isMultiple(of: 64) else { return linear }
            let layer = try RTR05TestLinear(weight: linear.weight, bias: linear.bias, seed: 228)
            refWeights[path] = (try layer.decodedDenseWeight(), linear.bias)
            return layer
        }
        quantizedModel.train(false)

        let refModel = try TinyModel.make(.qwen3Small)
        try swapLinears(in: refModel) { path, linear in
            guard let pair = refWeights[path] else { return linear }
            return Linear(weight: pair.0, bias: pair.1)
        }
        refModel.train(false)

        let prompt = MLXArray([Int32(3), 17, 42, 9])[.newAxis]
        let qPrefill = quantizedModel(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
        let rPrefill = refModel(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
        eval(qPrefill, rPrefill)
        #expect(maxAbsDiff(qPrefill, rPrefill) < 5e-2)
        #expect(argMax(qPrefill, axis: -1).asArray(Int32.self) == argMax(rPrefill, axis: -1).asArray(Int32.self))

        let decodeStep = MLXArray([Int32(19)])[.newAxis]
        let qDecode = quantizedModel(LMInput.Text(tokens: decodeStep), cache: nil, state: nil).logits.asType(.float32)
        let rDecode = refModel(LMInput.Text(tokens: decodeStep), cache: nil, state: nil).logits.asType(.float32)
        eval(qDecode, rDecode)
        #expect(maxAbsDiff(qDecode, rDecode) < 5e-2)
        #expect(argMax(qDecode, axis: -1).asArray(Int32.self) == argMax(rDecode, axis: -1).asArray(Int32.self))
    }

    private func makeValidStates(rows: Int, pairs: Int, seed: UInt64) -> MLXArray {
        var state = seed ^ 0x9E37_79B9_7F4A_7C15
        var out = [UInt16](repeating: 0, count: rows * pairs)
        for r in 0 ..< rows {
            var cur: UInt16 = 0
            for t in 0 ..< pairs {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z ^= (z >> 31)
                cur = ((cur & 511) << 1) | UInt16(z & 1)
                out[r * pairs + t] = cur
            }
        }
        return MLXArray(out, [rows, pairs])
    }

    private func referenceMatvec(x: MLXArray, dense: MLXArray, expertIDs: [UInt32], div: Int) -> MLXArray {
        let m = dense.dim(1)
        var rows: [MLXArray] = []
        for (slot, eid) in expertIDs.enumerated() {
            if eid == LAMQRowTrellis05Bit.sentinelExpertID {
                rows.append(MLXArray.zeros([1, m], dtype: .float32))
            } else {
                let xRow = x[slot / div].reshaped([1, dense.dim(2)])
                rows.append(matmul(xRow.asType(.float32), dense[Int(eid)].T))
            }
        }
        return rows.count == 1 ? rows[0] : concatenated(rows, axis: 0)
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    private func swapLinears(
        in model: Module,
        transform: (String, Linear) throws -> Module
    ) throws {
        var replacements: [(String, Module)] = []
        for (path, module) in model.leafModules().flattened() {
            if let linear = module as? Linear, type(of: module) == Linear.self {
                replacements.append((path, try transform(path, linear)))
            }
        }
        model.update(modules: ModuleChildren.unflattened(replacements))
        model.invalidateCompiledTraces()
    }
}
