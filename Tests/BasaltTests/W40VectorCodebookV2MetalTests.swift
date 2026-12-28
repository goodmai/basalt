import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 40 MACaQ-VQ v2 threadgroup-LUT and simdgroup Metal QMV/QMM/gather parity (#1801, #228)", .serialized)
struct W40VectorCodebookV2MetalTests {
    static let v2Layouts: [MACaQVQLayout] = [.singleU8, .residual2x8, .dim2U8, .sign4U8, .sign4U9]
    static let testDTypes: [DType] = [.float16, .bfloat16, .float32]

    @Test(
        "matmulV2 matches VectorCodebookV2Codec.dequantize + MLX.matmul across all 5 v2 layouts, K=64/128, T=1/2/8/9/16/64, and f16/bf16/f32 (#1801, #228)",
        arguments: testDTypes
    )
    func denseV2ParityAllLayoutsAndShapes(dtype: DType) throws {
        let tol = Self.tolerance(for: dtype)
        let outputs = 37
        for layout in Self.v2Layouts {
            for columns in [64, 128] {
                let weights = try Self.makeDenseWeights(
                    outputs: outputs, columns: columns, groupSize: 64, layout: layout, dtype: dtype
                )
                let denseRef = try VectorCodebookV2Codec.dequantize(weights, dtype: .float32)
                for rows in [1, 2, 8, 9, 16, 64] {
                    let x = Self.detMatrix(rows: rows, cols: columns).asType(dtype)
                    let gpu = VectorCodebookMetal.matmulV2(x, weights: weights, training: false)
                    let ref = MLX.matmul(x.asType(.float32), denseRef.T)
                    let trainRef = VectorCodebookMetal.matmulV2(x, weights: weights, training: true)
                    eval(gpu, ref, trainRef)
                    #expect(gpu.shape == [rows, outputs] && gpu.dtype == dtype)
                    let gap = abs(gpu.asType(.float32) - ref).max().item(Float.self)
                    let trainGap = abs(gpu.asType(.float32) - trainRef.asType(.float32)).max().item(Float.self)
                    #expect(gap <= tol, "dense \(layout.rawValue) \(dtype) K=\(columns) T=\(rows) gap=\(gap)")
                    #expect(trainGap <= tol, "dense-train \(layout.rawValue) \(dtype) K=\(columns) T=\(rows) gap=\(trainGap)")
                }
            }
        }
    }

    @Test(
        "gatherMatmulV2 matches per-expert VectorCodebookV2Codec.dequantize + MLX.matmul across all 5 v2 layouts, shared and per-expert codebooks, K=64/128, T=1/2/8/9/16/64, and invalid indices (#1801, #228)",
        arguments: testDTypes
    )
    func gatherV2ParitySharedAndPerExpert(dtype: DType) throws {
        let tol = Self.tolerance(for: dtype)
        let experts = 3
        let outputs = 35
        let indices = MLXArray([Int32(2), Int32(0), Int32(-1), Int32(1), Int32(99)])
        for layout in Self.v2Layouts {
            for columns in [64, 128] {
                let slices = try (0 ..< experts).map { e in
                    try Self.makeDenseWeights(
                        outputs: outputs, columns: columns, groupSize: 64, layout: layout, dtype: dtype, seed: e + 1
                    )
                }
                let codes = stacked(slices.map(\.codes), axis: 0)
                let scales = stacked(slices.map(\.scales), axis: 0)
                let variants: [(VectorCodebookV2Weights, String)] = [
                    (VectorCodebookV2Weights(
                        codes: codes, scales: scales, codebook: slices[0].codebook,
                        groupSize: 64, columns: columns, layout: layout
                    ), "shared"),
                    (VectorCodebookV2Weights(
                        codes: codes, scales: scales, codebook: stacked(slices.map(\.codebook), axis: 0),
                        groupSize: 64, columns: columns, layout: layout
                    ), "perExpert"),
                ]
                for (weights, mode) in variants {
                    let deqAll = try VectorCodebookV2Codec.dequantize(weights, dtype: .float32)
                    for rows in [1, 2, 8, 9, 16, 64] {
                        let x = Self.detMatrix(rows: 5 * rows, cols: columns).reshaped(5, rows, columns).asType(dtype)
                        let gpu = VectorCodebookMetal.gatherMatmulV2(
                            x, weights: weights, rhsIndices: indices, training: false
                        )
                        let ref = Self.referenceGather(x: x, dequantizedExperts: deqAll, indices: indices)
                        eval(gpu, ref)
                        #expect(gpu.shape == [5, rows, outputs] && gpu.dtype == dtype)
                        let gap = abs(gpu.asType(.float32) - ref).max().item(Float.self)
                        #expect(gap <= tol, "gather \(layout.rawValue) \(mode) \(dtype) K=\(columns) T=\(rows) gap=\(gap)")
                        #expect(abs(gpu[2].asType(.float32)).max().item(Float.self) == 0)
                        #expect(abs(gpu[4].asType(.float32)).max().item(Float.self) == 0)
                    }
                }
            }
        }
    }
}

extension W40VectorCodebookV2MetalTests {
    @Test("12-Round audit R1/R9: odd N, group sizes 32/64/128, non-contiguous slices, and sign4 bit-31 crossing with 7-word tail (#1801)")
    func oddShapesNonContiguousAndBitCrossing() throws {
        for layout in Self.v2Layouts {
            for groupSize in [32, 64, 128] {
                let columns = max(64, groupSize)
                for outputs in [1, 3, 7, 17, 33] {
                    let weights = try Self.makeDenseWeights(
                        outputs: outputs, columns: columns, groupSize: groupSize, layout: layout, dtype: .float16
                    )
                    let denseRef = try VectorCodebookV2Codec.dequantize(weights, dtype: .float32)
                    for rows in [1, 3, 8, 17] {
                        let xWide = Self.detMatrix(rows: columns + 8, cols: rows).T
                        let xSliced = xWide[0 ..< rows, 0 ..< columns].asType(.float16)
                        let gpu = VectorCodebookMetal.matmulV2(xSliced, weights: weights, training: false)
                        let ref = MLX.matmul(xSliced.asType(.float32), denseRef.T)
                        eval(gpu, ref)
                        let gap = abs(gpu.asType(.float32) - ref).max().item(Float.self)
                        #expect(gap <= 2.5e-2, "audit \(layout.rawValue) G=\(groupSize) N=\(outputs) T=\(rows) gap=\(gap)")
                    }
                }
            }
        }
        let s8 = try Self.makeDenseWeights(outputs: 4, columns: 64, groupSize: 64, layout: .sign4U8, dtype: .float32)
        let s9 = try Self.makeDenseWeights(outputs: 4, columns: 64, groupSize: 64, layout: .sign4U9, dtype: .float32)
        #expect(s8.codes.shape == [4, 6] && s9.codes.shape == [4, 7])
        let lastWord = s9.codes[0, 6].item(UInt32.self)
        #expect((lastWord >> 16) == 0)
    }

    @Test("12-Round audit R2/R3/R7/R10: DJ-12 <8-element buffers, zero/empty tensors, large FP16 scales, and CPU fallback (#1801)")
    func smallBuffersZeroExtremeAndCPUFallback() throws {
        let tinySign9 = try Self.makeDenseWeights(
            outputs: 1, columns: 64, groupSize: 64, layout: .sign4U9, dtype: .float16
        )
        #expect(tinySign9.codes.shape == [1, 7] && tinySign9.scales.shape == [1, 1])
        let tinyX = Self.detMatrix(rows: 1, cols: 64).asType(.float16)
        let tinyGatherW = VectorCodebookV2Weights(
            codes: tinySign9.codes.expandedDimensions(axis: 0),
            scales: tinySign9.scales.expandedDimensions(axis: 0),
            codebook: tinySign9.codebook,
            groupSize: 64,
            columns: 64,
            layout: .sign4U9
        )
        let tinyOut = VectorCodebookMetal.gatherMatmulV2(
            tinyX.expandedDimensions(axis: 0), weights: tinyGatherW, rhsIndices: MLXArray([Int32(0)]), training: false
        )
        let tinyRef = try VectorCodebookV2Codec.dequantize(tinySign9, dtype: .float32)
        let tinyExpected = MLX.matmul(tinyX.asType(.float32), tinyRef.T).expandedDimensions(axis: 0)
        eval(tinyOut, tinyExpected)
        #expect(abs(tinyOut.asType(.float32) - tinyExpected).max().item(Float.self) <= 2.5e-2)

        let zeroOut = VectorCodebookMetal.matmulV2(MLXArray.zeros([8, 64], dtype: .float16), weights: tinySign9)
        eval(zeroOut)
        #expect(zeroOut.shape == [8, 1] && abs(zeroOut.asType(.float32)).max().item(Float.self) == 0)
        #expect(VectorCodebookMetal.matmulV2(MLXArray.zeros([0, 64], dtype: .float16), weights: tinySign9).shape == [0, 1])

        let largeScales = MLXArray([Float(128.0)], [1, 1]).asType(.float16)
        let largeW = VectorCodebookV2Weights(
            codes: tinySign9.codes, scales: largeScales, codebook: tinySign9.codebook,
            groupSize: 64, columns: 64, layout: .sign4U9
        )
        let largeOut = VectorCodebookMetal.matmulV2(tinyX, weights: largeW, training: false)
        eval(largeOut)
        #expect(largeOut.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })

        let cpuRegistry = NativeKernelStatusRegistry()
        let cpuOut = VectorCodebookV2Dispatch.withStatusRegistry(cpuRegistry) {
            Device.withDefaultDevice(.cpu) {
                VectorCodebookMetal.matmulV2(tinyX, weights: tinySign9, training: false)
            }
        }
        eval(cpuOut)
        #expect(abs(cpuOut.asType(.float32) - tinyExpected.squeezed(axis: 0)).max().item(Float.self) <= 2.5e-2)
        let cpuEntry = try #require(
            cpuRegistry.snapshot().kernels.first { $0.name == VectorCodebookV2Dispatch.qmvKernelName }
        )
        #expect(cpuEntry.fallbackCount >= 1 && cpuEntry.lastError == "cpu_device")
    }

    @Test("NativeKernelStatusRegistry records hitCount > 0 and uses64BitOffsets == true for all 4 v2 Metal kernels without silent fallback (#1801)")
    func nativeKernelStatusRegistryRecordsHits() throws {
        let denseW = try Self.makeDenseWeights(
            outputs: 24, columns: 64, groupSize: 64, layout: .residual2x8, dtype: .float16
        )
        let gatherW = VectorCodebookV2Weights(
            codes: stacked([denseW.codes, denseW.codes], axis: 0),
            scales: stacked([denseW.scales, denseW.scales], axis: 0),
            codebook: denseW.codebook,
            groupSize: 64,
            columns: 64,
            layout: .residual2x8
        )
        let x1 = Self.detMatrix(rows: 1, cols: 64).asType(.float16)
        let x8 = Self.detMatrix(rows: 8, cols: 64).asType(.float16)
        let idx = MLXArray([Int32(0), Int32(1)])

        let registry = NativeKernelStatusRegistry()
        let (yQmv, yQmm, yGQmv, yGQmm) = VectorCodebookV2Dispatch.withStatusRegistry(registry) {
            let yQmv = VectorCodebookMetal.matmulV2(x1, weights: denseW, training: false)
            let yQmm = VectorCodebookMetal.matmulV2(x8, weights: denseW, training: false)
            let yGQmv = VectorCodebookMetal.gatherMatmulV2(
                stacked([x1, x1], axis: 0), weights: gatherW, rhsIndices: idx, training: false
            )
            let yGQmm = VectorCodebookMetal.gatherMatmulV2(
                stacked([x8, x8], axis: 0), weights: gatherW, rhsIndices: idx, training: false
            )
            return (yQmv, yQmm, yGQmv, yGQmm)
        }
        eval(yQmv, yQmm, yGQmv, yGQmm)

        let snapshot = registry.snapshot()
        let expectedNames = [
            VectorCodebookV2Dispatch.qmvKernelName,
            VectorCodebookV2Dispatch.qmmKernelName,
            VectorCodebookV2Dispatch.gatherQmvKernelName,
            VectorCodebookV2Dispatch.gatherQmmKernelName,
        ]
        for name in expectedNames {
            let entry = try #require(snapshot.kernels.first { $0.name == name }, "missing telemetry entry \(name)")
            #expect(entry.category == VectorCodebookV2Dispatch.telemetryCategory)
            #expect(entry.hitCount > 0, "\(name) hitCount=\(entry.hitCount)")
            #expect(entry.uses64BitOffsets, "\(name) uses64BitOffsets must be true")
            #expect(entry.fallbackCount == 0, "\(name) fallbackCount=\(entry.fallbackCount)")
        }

        let badRegistry = NativeKernelStatusRegistry()
        let badW = VectorCodebookV2Weights(
            codes: MLXArray.zeros([24, 3], dtype: .uint32), scales: denseW.scales, codebook: denseW.codebook,
            groupSize: 64, columns: 64, layout: .residual2x8
        )
        _ = VectorCodebookV2Dispatch.withStatusRegistry(badRegistry) {
            VectorCodebookMetal.matmulV2(x1, weights: badW, training: false)
        }
        let badEntry = try #require(
            badRegistry.snapshot().kernels.first { $0.name == VectorCodebookV2Dispatch.qmvKernelName }
        )
        #expect(badEntry.fallbackCount == 1 && badEntry.lastError == "shape_mismatch")
    }
}

extension W40VectorCodebookV2MetalTests {
    static func detMatrix(rows: Int, cols: Int, scale: Float = 0.25, offset: Float = 0.02) -> MLXArray {
        let vals = (0 ..< rows * cols).map { i in sin(Float(i * 19 + 7) * 0.023) * scale + offset }
        return MLXArray(vals, [rows, cols])
    }

    static func sampleCodebook(layout: MACaQVQLayout, dtype: DType, seed: Int = 0) -> MLXArray {
        switch layout {
        case .singleU8, .sign4U8:
            let vals = (0 ..< 256 * 4).map { i in
                let raw = cos(Float((i + seed * 17) * 13 + 5) * 0.041) * 0.85
                return layout.isSigned ? abs(raw) + 0.05 : raw
            }
            return MLXArray(vals, [256, 4]).asType(dtype)
        case .residual2x8:
            let vals = (0 ..< 2 * 256 * 4).map { i in
                let scale: Float = i < 1024 ? 0.75 : 0.35
                return sin(Float((i + seed * 23) * 11 + 3) * 0.037) * scale
            }
            return MLXArray(vals, [2, 256, 4]).asType(dtype)
        case .dim2U8:
            let vals = (0 ..< 256 * 2).map { i in
                cos(Float((i + seed * 29) * 17 + 1) * 0.053) * 0.85
            }
            return MLXArray(vals, [256, 2]).asType(dtype)
        case .sign4U9:
            let vals = (0 ..< 512 * 4).map { i in
                abs(sin(Float((i + seed * 31) * 7 + 9) * 0.029) * 0.85) + 0.05
            }
            return MLXArray(vals, [512, 4]).asType(dtype)
        case .singleU16:
            let vals = (0 ..< 64 * 4).map { i in cos(Float(i * 11 + 3) * 0.031) * 0.8 }
            return MLXArray(vals, [64, 4]).asType(dtype)
        }
    }

    static func packBitStreamRow(codeWords: [UInt32], bitsPerCode: Int, expectedWords: Int) -> [UInt32] {
        var words = [UInt32](repeating: 0, count: expectedWords)
        let mask = UInt32((1 << bitsPerCode) - 1)
        for (v, raw) in codeWords.enumerated() {
            let code = raw & mask
            let bitPos = v * bitsPerCode
            let wi = bitPos >> 5
            let sh = bitPos & 31
            words[wi] |= code << UInt32(sh)
            if sh + bitsPerCode > 32 {
                words[wi + 1] |= code >> UInt32(32 - sh)
            }
        }
        return words
    }

    static func makePackedCodes(
        rows: Int,
        columns: Int,
        layout: MACaQVQLayout,
        seed: Int = 0
    ) throws -> MLXArray {
        let wordsPerRow = try layout.physicalWordsPerRow(columns: columns)
        let numVecs = columns / layout.vectorDim
        let bitsPerCode = layout.bitsPerCodeWord
        var flat: [UInt32] = []
        flat.reserveCapacity(rows * wordsPerRow)
        for r in 0 ..< rows {
            var rowCodes: [UInt32] = []
            rowCodes.reserveCapacity(numVecs)
            for v in 0 ..< numVecs {
                let mix = r * 131 + v * 37 + seed * 53 + 17
                let code: UInt32 = switch layout {
                case .singleU8, .dim2U8:
                    UInt32(mix & 0xFF)
                case .residual2x8:
                    UInt32(mix & 0xFF) | (UInt32((mix * 7 + 19) & 0xFF) << 8)
                case .sign4U8:
                    UInt32(mix & 0xFF) | (UInt32((r + v * 3 + seed) & 0xF) << 8)
                case .sign4U9:
                    UInt32((mix + (v & 1) * 256) & 0x1FF) | (UInt32((r * 5 + v * 7 + seed + 1) & 0xF) << 9)
                case .singleU16:
                    UInt32(mix & 0x3F)
                }
                rowCodes.append(code)
            }
            flat.append(contentsOf: packBitStreamRow(
                codeWords: rowCodes, bitsPerCode: bitsPerCode, expectedWords: wordsPerRow
            ))
        }
        return MLXArray(flat, [rows, wordsPerRow])
    }

    static func makeDenseWeights(
        outputs: Int,
        columns: Int,
        groupSize: Int,
        layout: MACaQVQLayout,
        dtype: DType,
        seed: Int = 0
    ) throws -> VectorCodebookV2Weights {
        let codes = try makePackedCodes(rows: outputs, columns: columns, layout: layout, seed: seed)
        let groups = columns / groupSize
        let scaleVals = (0 ..< outputs * groups).map { i in
            Float(0.25 + 0.55 * abs(sin(Float((i + seed * 11) * 29 + 3) * 0.071)))
        }
        let scales = MLXArray(scaleVals, [outputs, groups]).asType(dtype)
        let cb = sampleCodebook(layout: layout, dtype: dtype, seed: seed)
        return VectorCodebookV2Weights(
            codes: codes, scales: scales, codebook: cb, groupSize: groupSize, columns: columns, layout: layout
        )
    }

    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 2e-3
        case .float16: 2.5e-2
        case .bfloat16: 0.2
        default: 2e-3
        }
    }

    static func referenceGather(x: MLXArray, dequantizedExperts: MLXArray, indices: MLXArray) -> MLXArray {
        let rows = x.dim(1)
        let outputs = dequantizedExperts.dim(1)
        let experts = dequantizedExperts.dim(0)
        let picks = indices.asType(.int64).asArray(Int64.self)
        let pieces = picks.enumerated().map { b, e -> MLXArray in
            guard e >= 0, e < Int64(experts) else {
                return MLXArray.zeros([1, rows, outputs], dtype: .float32)
            }
            return MLX.matmul(x[b].asType(.float32), dequantizedExperts[Int(e)].T).expandedDimensions(axis: 0)
        }
        return concatenated(pieces, axis: 0)
    }
}
