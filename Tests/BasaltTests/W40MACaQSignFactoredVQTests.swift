import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 40 sign-factored 4D vector quantization (sign4_u8 & sign4_u9) (#1799)", .serialized)
struct W40MACaQSignFactoredVQTests {
    @Test("packSign4 and unpackSign4 roundtrip bit-31 crossings and zero tail bits for sign4_u8 and sign4_u9 on K=64 and K=128",
          arguments: [
            (MACaQVQLayout.sign4U8, 64, 6),
            (MACaQVQLayout.sign4U8, 128, 12),
            (MACaQVQLayout.sign4U9, 64, 7),
            (MACaQVQLayout.sign4U9, 128, 13),
          ])
    func packUnpackRoundtripAndTailBits(layout: MACaQVQLayout, columns: Int, expectedWords: Int) throws {
        let rows = 5
        let numVecs = columns / 4
        let bits = layout.bitsPerCodeWord
        let magBits = layout.magnitudeBits
        let mask = UInt32((1 << bits) - 1)
        let dirtyUpper = ~mask
        var rawValues: [UInt32] = []
        rawValues.reserveCapacity(rows * numVecs)
        for r in 0 ..< rows {
            for v in 0 ..< numVecs {
                let mag = UInt32((r * 73 + v * 37 + 19) & ((1 << magBits) - 1))
                let signNibble = UInt32((r * 5 + v * 3 + 1) & 0xF)
                rawValues.append(mag | (signNibble << UInt32(magBits)) | dirtyUpper)
            }
        }
        let codeWords = MLXArray(rawValues, [rows, numVecs])
        let packed = try MACaQSignFactoredVQ.packSign4(codeWords, layout: layout)
        eval(packed)
        #expect(packed.dtype == .uint32 && packed.shape == [rows, expectedWords])
        let packedHost = packed.asArray(UInt32.self)
        let refPacked = Self.scalarPack(rawValues, rows: rows, numVecs: numVecs, bits: bits, wordsPerRow: expectedWords)
        #expect(packedHost == refPacked)
        let tailBits = expectedWords * 32 - numVecs * bits
        if tailBits > 0 {
            let tailMask = ~((UInt32(1) << UInt32(32 - tailBits)) - 1)
            for r in 0 ..< rows {
                #expect((packedHost[r * expectedWords + expectedWords - 1] & tailMask) == 0)
            }
        }
        let (indices, signs) = try MACaQSignFactoredVQ.unpackSign4(packed, columns: columns, layout: layout)
        eval(indices, signs)
        #expect(indices.dtype == .uint16 && indices.shape == [rows, numVecs])
        #expect(signs.dtype == .float32 && signs.shape == [rows, numVecs, 4])
        let idxHost = indices.asArray(UInt16.self)
        let signHost = signs.asArray(Float.self)
        let magMask = UInt32((1 << magBits) - 1)
        for i in 0 ..< (rows * numVecs) {
            let expectedWord = rawValues[i] & mask
            #expect(UInt32(idxHost[i]) == (expectedWord & magMask))
            for lane in 0 ..< 4 {
                let expectedSign: Float = ((expectedWord >> UInt32(magBits + lane)) & 1) == 1 ? -1.0 : 1.0
                #expect(signHost[i * 4 + lane] == expectedSign)
            }
        }
    }

    @Test("Bit-31 word boundary crossing at v=2 for 12-bit (bitPos 24..36) and 13-bit (bitPos 26..39) matches exact bit positions and ignores dirty tail bits")
    func explicitBit31CrossingsAndDirtyTailTolerance() throws {
        let cw12: [UInt32] = [0xABC, 0x567, 0xF9A]
        let p12 = try MACaQSignFactoredVQ.packSign4(MLXArray(cw12, [3]), layout: .sign4U8)
        eval(p12)
        let words12 = p12.asArray(UInt32.self)
        #expect(words12.count == 2)
        #expect(words12[0] == (0xABC | (0x567 << 12) | ((0xF9A & 0xFF) << 24)))
        #expect(words12[1] == (0xF9A >> 8))
        #expect((words12[1] & 0xFFFF_FFF0) == 0)
        let dirty12 = MLXArray([words12[0], words12[1] | 0xFFFF_FFF0], [2])
        let (idx12, sgn12) = try MACaQSignFactoredVQ.unpackSign4(dirty12, columns: 12, layout: .sign4U8)
        eval(idx12, sgn12)
        #expect(idx12.asArray(UInt16.self) == [0xBC, 0x67, 0x9A])
        #expect(sgn12.asArray(Float.self) == [1, -1, 1, -1, -1, 1, -1, 1, -1, -1, -1, -1])

        let cw13: [UInt32] = [0x15A3, 0x0C3F, 0x1F6D]
        let p13 = try MACaQSignFactoredVQ.packSign4(MLXArray(cw13, [3]), layout: .sign4U9)
        eval(p13)
        let words13 = p13.asArray(UInt32.self)
        #expect(words13.count == 2)
        #expect(words13[0] == (0x15A3 | (0x0C3F << 13) | ((0x1F6D & 0x3F) << 26)))
        #expect(words13[1] == (0x1F6D >> 6))
        #expect((words13[1] & 0xFFFF_FF80) == 0)
        let dirty13 = MLXArray([words13[0], words13[1] | 0xFFFF_FF80], [2])
        let (idx13, sgn13) = try MACaQSignFactoredVQ.unpackSign4(dirty13, columns: 12, layout: .sign4U9)
        eval(idx13, sgn13)
        #expect(idx13.asArray(UInt16.self) == [0x1A3, 0x03F, 0x16D])
        #expect(sgn13.asArray(Float.self) == [1, -1, 1, -1, 1, -1, -1, 1, -1, -1, -1, -1])
    }

    @Test("quantizeSign4 canonicalizes both -0.0 and +0.0 to sign bit 0 (+1.0) across float32 and float16 inputs",
          arguments: [MACaQVQLayout.sign4U8, MACaQVQLayout.sign4U9])
    func strictZeroSignCanonicalization(layout: MACaQVQLayout) throws {
        let negZero = Float(bitPattern: 0x8000_0000)
        let posZero = Float(0.0)
        #expect(negZero.sign == .minus && negZero == 0.0)
        var row0 = [Float](repeating: negZero, count: 64)
        for i in stride(from: 0, to: 64, by: 2) {
            row0[i] = posZero
        }
        var row1 = [Float](repeating: 0.5, count: 64)
        row1[0] = negZero
        row1[1] = posZero
        row1[2] = -0.75
        row1[3] = 0.75
        row1[8] = -0.25
        row1[9] = negZero
        row1[10] = posZero
        row1[11] = -1.25
        let cb = Self.unsignedCodebook(entries: layout.expectedCodebookEntries.lowerBound, seed: 13)
        for dtype in [DType.float32, DType.float16] {
            let weight = MLXArray(row0 + row1, [2, 64]).asType(dtype)
            let (codes, _) = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb, groupSize: 64, layout: layout)
            let (_, signs) = try MACaQSignFactoredVQ.unpackSign4(codes, columns: 64, layout: layout)
            eval(signs)
            let host = signs.asArray(Float.self)
            for col in 0 ..< 64 {
                #expect(host[col] == 1.0)
            }
            #expect(host[64 + 0] == 1.0 && host[64 + 1] == 1.0 && host[64 + 2] == -1.0 && host[64 + 3] == 1.0)
            #expect(host[64 + 8] == -1.0 && host[64 + 9] == 1.0 && host[64 + 10] == 1.0 && host[64 + 11] == -1.0)
        }
    }
}

extension W40MACaQSignFactoredVQTests {
    @Test("dequantizeSign4 matches scalar reference for 2D dense and 3D shared/per-expert codebooks across sign4_u8, sign4_u9, K=64/128, and dtypes",
          arguments: [MACaQVQLayout.sign4U8, MACaQVQLayout.sign4U9])
    func dequantizeDenseAndPerExpertParity(layout: MACaQVQLayout) throws {
        let entries = layout.expectedCodebookEntries.lowerBound
        let sharedCB = Self.unsignedCodebook(entries: entries, seed: 29)
        let experts = 3
        let perExpertCB = stacked((0 ..< experts).map { e in
            Self.unsignedCodebook(entries: entries, seed: 41 + UInt64(e * 17))
        }, axis: 0)
        for columns in [64, 128] {
            for groupSize in [32, 64, 128] where columns.isMultiple(of: groupSize) {
                let denseW = Self.gaussianMatrix(rows: 7, cols: columns, seed: 101 + UInt64(columns + groupSize))
                let denseQ = try MACaQSignFactoredVQ.quantizeSign4(denseW, codebook: sharedCB, groupSize: groupSize, layout: layout)
                for dtype in [DType.float32, DType.float16, DType.bfloat16] {
                    let got = try MACaQSignFactoredVQ.dequantizeSign4(
                        codes: denseQ.codes, scales: denseQ.scales, codebook: sharedCB,
                        groupSize: groupSize, layout: layout, dtype: dtype)
                    eval(got)
                    #expect(got.shape == [7, columns] && got.dtype == dtype)
                    let ref = Self.scalarDequantizeDense(
                        codes: denseQ.codes, scales: denseQ.scales, codebook: sharedCB,
                        columns: columns, groupSize: groupSize, layout: layout)
                    let gap = Self.maxAbsDiff(got.asType(.float32).asArray(Float.self), ref)
                    let tol: Float = dtype == .float32 ? 1e-5 : (dtype == .float16 ? 2e-3 : 2e-2)
                    #expect(gap <= tol)
                }
                let moeW = Self.gaussianMatrix(rows: experts * 5, cols: columns, seed: 202 + UInt64(columns)).reshaped(experts, 5, columns)
                let sharedQ = try MACaQSignFactoredVQ.quantizeSign4(moeW, codebook: sharedCB, groupSize: groupSize, layout: layout)
                let sharedDeq = try MACaQSignFactoredVQ.dequantizeSign4(
                    codes: sharedQ.codes, scales: sharedQ.scales, codebook: sharedCB,
                    groupSize: groupSize, layout: layout, dtype: .float32)
                let expertQ = try MACaQSignFactoredVQ.quantizeSign4(moeW, codebook: perExpertCB, groupSize: groupSize, layout: layout)
                let expertDeq = try MACaQSignFactoredVQ.dequantizeSign4(
                    codes: expertQ.codes, scales: expertQ.scales, codebook: perExpertCB,
                    groupSize: groupSize, layout: layout, dtype: .float32)
                eval(sharedDeq, expertDeq)
                #expect(sharedDeq.shape == [experts, 5, columns] && expertDeq.shape == [experts, 5, columns])
                let sharedRef = Self.scalarDequantizeMoE(
                    codes: sharedQ.codes, scales: sharedQ.scales, codebook: sharedCB,
                    columns: columns, groupSize: groupSize, layout: layout)
                let expertRef = Self.scalarDequantizeMoE(
                    codes: expertQ.codes, scales: expertQ.scales, codebook: perExpertCB,
                    columns: columns, groupSize: groupSize, layout: layout)
                #expect(Self.maxAbsDiff(sharedDeq.asArray(Float.self), sharedRef) <= 1e-5)
                #expect(Self.maxAbsDiff(expertDeq.asArray(Float.self), expertRef) <= 1e-5)
            }
        }
    }

    @Test("fitUnsignedCodebook + quantizeSign4 beats unfactored 256-entry 4D VQ MSE on synthetic Gaussian weights and handles small/subsampled tensors")
    func orthantFoldedQualityBeatsUnfactoredVQ() throws {
        let weight = Self.gaussianMatrix(rows: 128, cols: 128, seed: 777)
        let unfactoredCB = VectorCodebookMetal.fitCodebook(weight, groupSize: 64, codebookSize: 256, seed: 7)
        let unfactoredQ = VectorCodebookMetal.quantized(weight, codebook: unfactoredCB, groupSize: 64)
        let unfactoredDeq = VectorCodebookMetal.dequantized(unfactoredQ, dtype: .float32)
        let mseUnfactored = mean((unfactoredDeq - weight).square())

        let cbU8 = MACaQSignFactoredVQ.fitUnsignedCodebook(weight, groupSize: 64, layout: .sign4U8, seed: 7)
        let qU8 = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cbU8, groupSize: 64, layout: .sign4U8)
        let deqU8 = try MACaQSignFactoredVQ.dequantizeSign4(
            codes: qU8.codes, scales: qU8.scales, codebook: cbU8, groupSize: 64, layout: .sign4U8, dtype: .float32)
        let mseU8 = mean((deqU8 - weight).square())

        let cbU9 = MACaQSignFactoredVQ.fitUnsignedCodebook(weight, groupSize: 64, layout: .sign4U9, maxSamples: 2_048, seed: 7)
        let qU9 = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cbU9, groupSize: 64, layout: .sign4U9)
        let deqU9 = try MACaQSignFactoredVQ.dequantizeSign4(
            codes: qU9.codes, scales: qU9.scales, codebook: cbU9, groupSize: 64, layout: .sign4U9, dtype: .float32)
        let mseU9 = mean((deqU9 - weight).square())

        eval(cbU8, cbU9, mseUnfactored, mseU8, mseU9)
        #expect(cbU8.shape == [256, 4] && cbU8.dtype == .bfloat16)
        #expect(cbU9.shape == [512, 4] && cbU9.dtype == .bfloat16)
        #expect(cbU8.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite && $0 >= 0 })
        #expect(cbU9.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite && $0 >= 0 })
        let mBase = mseUnfactored.item(Float.self)
        let m8 = mseU8.item(Float.self)
        let m9 = mseU9.item(Float.self)
        #expect(m8.isFinite && m9.isFinite && mBase.isFinite)
        #expect(m8 < mBase, "sign4_u8 MSE \(m8) must be lower than unfactored 256-VQ MSE \(mBase)")
        #expect(m9 < mBase, "sign4_u9 MSE \(m9) must be lower than unfactored 256-VQ MSE \(mBase)")

        let tiny = Self.gaussianMatrix(rows: 8, cols: 64, seed: 55)
        let tinyCB = MACaQSignFactoredVQ.fitUnsignedCodebook(tiny, groupSize: 64, layout: .sign4U9, seed: 3)
        eval(tinyCB)
        #expect(tinyCB.shape == [512, 4] && tinyCB.dtype == .bfloat16)
        let tinyQ = try MACaQSignFactoredVQ.quantizeSign4(tiny, codebook: tinyCB, groupSize: 64, layout: .sign4U9)
        let tinyDeq = try MACaQSignFactoredVQ.dequantizeSign4(
            codes: tinyQ.codes, scales: tinyQ.scales, codebook: tinyCB, groupSize: 64, layout: .sign4U9, dtype: .float32)
        eval(tinyDeq)
        #expect(tinyDeq.shape == [8, 64])
    }
}

extension W40MACaQSignFactoredVQTests {
    @Test("Sign-factored VQ rejects all non-signed layouts across pack, unpack, quantize, and dequantize",
          arguments: [MACaQVQLayout.singleU16, .singleU8, .residual2x8, .dim2U8])
    func rejectsNonSignedLayouts(unsupported: MACaQVQLayout) throws {
        let cb256 = Self.unsignedCodebook(entries: 256, seed: 1)
        let weight = Self.gaussianMatrix(rows: 4, cols: 64, seed: 9)
        let validQ = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb256, groupSize: 64, layout: .sign4U8)
        #expect(throws: BasaltError.self) {
            _ = try MACaQSignFactoredVQ.packSign4(MLXArray.zeros([2, 16], dtype: .uint16), layout: unsupported)
        }
        #expect(throws: BasaltError.self) {
            _ = try MACaQSignFactoredVQ.unpackSign4(validQ.codes, columns: 64, layout: unsupported)
        }
        #expect(throws: BasaltError.self) {
            _ = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb256, groupSize: 64, layout: unsupported)
        }
        #expect(throws: BasaltError.self) {
            _ = try MACaQSignFactoredVQ.dequantizeSign4(
                codes: validQ.codes, scales: validQ.scales, codebook: cb256,
                groupSize: 64, layout: unsupported, dtype: .float32)
        }
    }

    @Test("Sign-factored VQ rejects invalid ranks, dtypes, word counts, group sizes, and mismatched codebooks")
    func rejectsInvalidShapesAndCodebooks() throws {
        let cb256 = Self.unsignedCodebook(entries: 256, seed: 1)
        let cb512 = Self.unsignedCodebook(entries: 512, seed: 2)
        let weight = Self.gaussianMatrix(rows: 4, cols: 64, seed: 9)
        let validQ = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb256, groupSize: 64, layout: .sign4U8)
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.packSign4(MLXArray(UInt32(0)), layout: .sign4U8) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.packSign4(MLXArray.zeros([2, 16], dtype: .float32), layout: .sign4U8) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.packSign4(MLXArray.zeros([2, 0], dtype: .uint32), layout: .sign4U8) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.unpackSign4(validQ.codes.asType(.uint16), columns: 64, layout: .sign4U8) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.unpackSign4(validQ.codes, columns: 64, layout: .sign4U9) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.unpackSign4(validQ.codes, columns: 62, layout: .sign4U8) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb512, groupSize: 64, layout: .sign4U8) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb256, groupSize: 64, layout: .sign4U9) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb256, groupSize: 16, layout: .sign4U8) }
        #expect(throws: BasaltError.self) { _ = try MACaQSignFactoredVQ.quantizeSign4(MLXArray.zeros([64], dtype: .float32), codebook: cb256, groupSize: 64, layout: .sign4U8) }
        #expect(throws: BasaltError.self) {
            _ = try MACaQSignFactoredVQ.dequantizeSign4(
                codes: validQ.codes, scales: MLXArray.zeros([3, 1], dtype: .bfloat16),
                codebook: cb256, groupSize: 64, layout: .sign4U8, dtype: .float32)
        }
        #expect(throws: BasaltError.self) {
            _ = try MACaQSignFactoredVQ.dequantizeSign4(
                codes: validQ.codes, scales: validQ.scales,
                codebook: MLXArray.zeros([2, 256, 4], dtype: .bfloat16),
                groupSize: 64, layout: .sign4U8, dtype: .float32)
        }
    }

    @Test("CPU device execution matches GPU on pack, unpack, quantize, and dequantize and handles empty and float64 inputs")
    func cpuGpuParityAndEdgeCases() throws {
        let weight = Self.gaussianMatrix(rows: 6, cols: 64, seed: 314)
        let cb = Self.unsignedCodebook(entries: 512, seed: 271)
        let rawCodes = MLXArray((0 ..< 96).map { UInt32(($0 * 89 + 17) & 0x1FFF) }, [6, 16])
        eval(weight, cb, rawCodes)
        let gpuPacked = try MACaQSignFactoredVQ.packSign4(rawCodes, layout: .sign4U9)
        let gpuQ = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb, groupSize: 64, layout: .sign4U9)
        let gpuD = try MACaQSignFactoredVQ.dequantizeSign4(
            codes: gpuQ.codes, scales: gpuQ.scales, codebook: cb, groupSize: 64, layout: .sign4U9, dtype: .float32)
        eval(gpuPacked, gpuQ.codes, gpuQ.scales, gpuD)
        let (cpuPacked, cpuDeq, cpuQDeq): (MLXArray, MLXArray, MLXArray) = try Device.withDefaultDevice(.cpu) {
            let p = try MACaQSignFactoredVQ.packSign4(rawCodes, layout: .sign4U9)
            let d = try MACaQSignFactoredVQ.dequantizeSign4(
                codes: gpuQ.codes, scales: gpuQ.scales, codebook: cb, groupSize: 64, layout: .sign4U9, dtype: .float32)
            let q = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: cb, groupSize: 64, layout: .sign4U9)
            let qd = try MACaQSignFactoredVQ.dequantizeSign4(
                codes: q.codes, scales: q.scales, codebook: cb, groupSize: 64, layout: .sign4U9, dtype: .float32)
            eval(p, d, qd)
            return (p, d, qd)
        }
        #expect(cpuPacked.asArray(UInt32.self) == gpuPacked.asArray(UInt32.self))
        #expect(Self.maxAbsDiff(cpuDeq.asArray(Float.self), gpuD.asArray(Float.self)) <= 1e-5)
        #expect(Self.maxAbsDiff(cpuQDeq.asArray(Float.self), gpuD.asArray(Float.self)) <= 1e-3)

        let emptyQ = try MACaQSignFactoredVQ.quantizeSign4(MLXArray.zeros([0, 64], dtype: .float32), codebook: cb, groupSize: 64, layout: .sign4U9)
        #expect(emptyQ.codes.shape == [0, 7] && emptyQ.scales.shape == [0, 1])
        let emptyD = try MACaQSignFactoredVQ.dequantizeSign4(
            codes: emptyQ.codes, scales: emptyQ.scales, codebook: cb, groupSize: 64, layout: .sign4U9, dtype: .float32)
        #expect(emptyD.shape == [0, 64] && emptyD.dtype == .float32)
        let f64D = try MACaQSignFactoredVQ.dequantizeSign4(
            codes: gpuQ.codes, scales: gpuQ.scales, codebook: cb, groupSize: 64, layout: .sign4U9, dtype: .float64)
        eval(f64D)
        #expect(f64D.shape == [6, 64] && f64D.dtype == .float64)
    }
}

private extension W40MACaQSignFactoredVQTests {
    static func gaussianMatrix(rows: Int, cols: Int, seed: UInt64) -> MLXArray {
        var rng = SplitMix64(seed: seed)
        let count = rows * cols
        var vals: [Float] = []
        vals.reserveCapacity(count)
        let scale = 1.0 / Double(1 << 53)
        while vals.count < count {
            let u1 = max(Double(rng.next() >> 11) * scale, 1e-12)
            let u2 = Double(rng.next() >> 11) * scale
            let r = (-2.0 * Foundation.log(u1)).squareRoot()
            let theta = 2.0 * Double.pi * u2
            vals.append(Float(r * Foundation.cos(theta)))
            if vals.count < count {
                vals.append(Float(r * Foundation.sin(theta)))
            }
        }
        return MLXArray(vals, [rows, cols])
    }

    static func unsignedCodebook(entries: Int, seed: UInt64) -> MLXArray {
        var rng = SplitMix64(seed: seed)
        let scale = 1.0 / Double(1 << 53)
        var vals: [Float] = []
        vals.reserveCapacity(entries * 4)
        for _ in 0 ..< (entries * 4) {
            vals.append(Float(Double(rng.next() >> 11) * scale * 2.0))
        }
        return MLXArray(vals, [entries, 4]).asType(.bfloat16)
    }

    static func scalarPack(
        _ codeWords: [UInt32],
        rows: Int,
        numVecs: Int,
        bits: Int,
        wordsPerRow: Int
    ) -> [UInt32] {
        let mask = UInt32((1 << bits) - 1)
        var out = [UInt32](repeating: 0, count: rows * wordsPerRow)
        for r in 0 ..< rows {
            let rowBase = r * wordsPerRow
            for v in 0 ..< numVecs {
                let code = codeWords[r * numVecs + v] & mask
                let bitPos = v * bits
                let wordIdx = bitPos >> 5
                let shift = bitPos & 31
                out[rowBase + wordIdx] |= code << UInt32(shift)
                if shift + bits > 32 {
                    out[rowBase + wordIdx + 1] |= code >> UInt32(32 - shift)
                }
            }
        }
        return out
    }

    static func scalarDequantizeDense(
        codes: MLXArray,
        scales: MLXArray,
        codebook: MLXArray,
        columns: Int,
        groupSize: Int,
        layout: MACaQVQLayout
    ) -> [Float] {
        eval(codes, scales, codebook)
        let rows = codes.dim(0)
        let wordsPerRow = codes.dim(1)
        let groups = columns / groupSize
        let numVecs = columns / 4
        let bits = layout.bitsPerCodeWord
        let magBits = layout.magnitudeBits
        let codeMask = UInt32((1 << bits) - 1)
        let magMask = UInt32((1 << magBits) - 1)
        let words = codes.asArray(UInt32.self)
        let sc = scales.asType(.float32).asArray(Float.self)
        let cb = codebook.asType(.float32).asArray(Float.self)
        var out = [Float](repeating: 0, count: rows * columns)
        for r in 0 ..< rows {
            for v in 0 ..< numVecs {
                let bitPos = v * bits
                let wIdx = bitPos >> 5
                let shift = bitPos & 31
                let lo = words[r * wordsPerRow + wIdx] >> UInt32(shift)
                let hi = shift + bits > 32 ? (words[r * wordsPerRow + wIdx + 1] << UInt32(32 - shift)) : 0
                let raw = (lo | hi) & codeMask
                let idx = Int(raw & magMask)
                for lane in 0 ..< 4 {
                    let col = v * 4 + lane
                    let signBit = (raw >> UInt32(magBits + lane)) & 1
                    let sign: Float = signBit == 1 ? -1.0 : 1.0
                    let s = sc[r * groups + col / groupSize]
                    out[r * columns + col] = cb[idx * 4 + lane] * sign * s
                }
            }
        }
        return out
    }

    static func scalarDequantizeMoE(
        codes: MLXArray,
        scales: MLXArray,
        codebook: MLXArray,
        columns: Int,
        groupSize: Int,
        layout: MACaQVQLayout
    ) -> [Float] {
        let experts = codes.dim(0)
        var out: [Float] = []
        out.reserveCapacity(experts * codes.dim(1) * columns)
        for e in 0 ..< experts {
            let cb = codebook.ndim == 3 ? codebook[e] : codebook
            out.append(contentsOf: scalarDequantizeDense(
                codes: codes[e], scales: scales[e], codebook: cb,
                columns: columns, groupSize: groupSize, layout: layout))
        }
        return out
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        var worst: Float = 0
        for i in lhs.indices {
            worst = max(worst, Swift.abs(lhs[i] - rhs[i]))
        }
        return worst
    }
}
