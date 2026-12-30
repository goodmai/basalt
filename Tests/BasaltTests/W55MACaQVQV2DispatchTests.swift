import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 55 MACaQ-VQ v2 roofline dispatch policy, telemetry & multi-M parity (#1801, #1802, #228)", .serialized)
struct W55MACaQVQV2DispatchTests {
    static let multiMRows = [1, 2, 4, 8, 16, 32]
    static let primaryLayouts: [MACaQVQLayout] = [.residual2x8, .sign4U8]
    static let testDTypes: [DType] = [.float16, .bfloat16, .float32]

    @Test(
        "MACaQ-VQ v2 residual_2x8 and sign4_u8 matmulV2 match dense dequantized reference across M=1,2,4,8,16,32 with expected QMV/QMM dispatch telemetry (#1801, #228)",
        arguments: primaryLayouts
    )
    func multiMParityAndKernelRouteSelection(layout: MACaQVQLayout) throws {
        let outputs = 37
        let columns = 128
        let gpuCtx = MACaQVQV2ExecutionContext(workload: .dense, isGPU: true, envDisabled: false)
        let metalActive = Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled
        for dtype in Self.testDTypes {
            let weights = try Self.makeDenseWeights(
                outputs: outputs, columns: columns, groupSize: 64, layout: layout, dtype: dtype
            )
            let denseRef = try VectorCodebookV2Codec.dequantize(weights, dtype: .float32)
            for m in Self.multiMRows {
                let decision = VectorCodebookMetal.dispatchDecision(
                    for: layout, rows: m, outDim: outputs, inDim: columns, groupSize: 64, context: gpuCtx
                )
                let expectedPath: MACaQVQV2KernelPath = m <= MACaQVQV2DispatchPolicy.qmvMaxRows
                    ? .qmvThreadgroupLUT
                    : .qmmSimdgroup8x8
                let expectedName = expectedPath == .qmvThreadgroupLUT
                    ? MACaQVQV2DispatchPolicy.qmvKernelName
                    : MACaQVQV2DispatchPolicy.qmmKernelName
                #expect(decision.path == expectedPath)
                #expect(decision.kernelName == expectedName)
                #expect(decision.isNativeMetal && decision.fallbackReason == nil && decision.uses64BitOffsets)
                #expect(decision.nativeKernelStatus.hasPrefix("native:\(expectedName)"))
                try Self.assertSingleMParity(
                    weights: weights, denseRef: denseRef, rows: m,
                    decision: decision, verifyGPUHits: metalActive
                )
            }
        }
    }

    @Test(
        "TinyModel(.qwen3Small) MACaQQuantizedLinear v2 layer and full-model greedy token parity for residual_2x8 and sign4_u8 across QMV decode and QMM prefill (#1801, #228)",
        arguments: primaryLayouts
    )
    func tinyModelLayerAndGreedyTokenParity(layout: MACaQVQLayout) throws {
        let model = try TinyModel.make(.qwen3Small)
        let target = try #require(
            model.namedModules().first { _, module in
                guard let linear = module as? Linear, !(linear is any Quantized) else { return false }
                return linear.shape.1 == 64 && linear.shape.0 >= 64
            }
        )
        let linear = try #require(target.1 as? Linear)
        let v2Layer = try Self.makeQuantizedV2Layer(from: linear, layout: layout)
        try FlintModel.applyLeafModuleUpdatesChecked([(target.0, v2Layer)], in: model)
        model.invalidateCompiledTraces()
        model.train(false)

        try Self.assertDirectLayerParity(layer: v2Layer, inDim: linear.shape.1, outDim: linear.shape.0)

        let tokenSequences: [(tokens: [Int32], expectedKernel: String)] = [
            ([5], MACaQVQV2DispatchPolicy.qmvKernelName),
            ([5, 19, 42, 7], MACaQVQV2DispatchPolicy.qmvKernelName),
            ([5, 19, 42, 7, 88, 13, 64, 21], MACaQVQV2DispatchPolicy.qmmKernelName),
            ([5, 19, 42, 7, 88, 13, 64, 21, 3, 99, 17, 128, 44, 71, 200, 11], MACaQVQV2DispatchPolicy.qmmKernelName),
        ]
        let metalActive = Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled
        for item in tokenSequences {
            let ids = MLXArray(item.tokens)[.newAxis]
            let registry = NativeKernelStatusRegistry()
            v2Layer.useVectorCodebookKernel = true
            let gpuLogits = VectorCodebookV2Dispatch.withStatusRegistry(registry) {
                model(ids, cache: nil).asType(.float32)
            }
            v2Layer.useVectorCodebookKernel = false
            let refLogits = model(ids, cache: nil).asType(.float32)
            eval(gpuLogits, refLogits)
            let vals = gpuLogits.asArray(Float.self)
            #expect(vals.allSatisfy { $0.isFinite })
            let gap = abs(gpuLogits - refLogits).max().item(Float.self)
            #expect(gap < 1e-2, "TinyModel \(layout.rawValue) T=\(item.tokens.count) gap=\(gap)")
            let gpuGreedy = argMax(gpuLogits, axis: -1).asArray(Int32.self)
            let refGreedy = argMax(refLogits, axis: -1).asArray(Int32.self)
            #expect(gpuGreedy == refGreedy)
            if metalActive {
                let entry = try #require(registry.snapshot().kernels.first { $0.name == item.expectedKernel })
                #expect(entry.hitCount > 0 && entry.fallbackCount == 0 && entry.uses64BitOffsets)
            }
        }
    }
}

extension W55MACaQVQV2DispatchTests {
    @Test("Roofline dispatch policy handles single_u8/residual_2x8/sign4_u8, unaligned K, tiny N, large M, zero rows, legacy v1, and runtime fallback gates (#1801, #1802)")
    func dispatchPolicyEdgeCasesAndRegimes() throws {
        let gpuCtx = MACaQVQV2ExecutionContext(workload: .dense, isGPU: true, envDisabled: false)
        for layout in [MACaQVQLayout.singleU8, .residual2x8, .sign4U8, .dim2U8, .sign4U9] {
            for m in [1, 2, 4, 7] {
                let d = VectorCodebookMetal.dispatchDecision(
                    for: layout, rows: m, outDim: 256, inDim: 128, groupSize: 64, context: gpuCtx
                )
                #expect(d.path == .qmvThreadgroupLUT && d.regime == .bandwidthBoundQMV && d.tiles.threadgroupSize == 128)
            }
            for m in [8, 16, 32, 4096, 65_536] {
                let d = VectorCodebookMetal.dispatchDecision(
                    for: layout, rows: m, outDim: 256, inDim: 128, groupSize: 64, context: gpuCtx
                )
                #expect(d.path == .qmmSimdgroup8x8 && d.regime == .computeTiledQMM && d.tiles.threadgroupSize == 64)
                #expect(d.tiles.mTiles == ((m - 1) / 16) + 1)
            }
            for lutF32 in [false, true] {
                for path in [MACaQVQV2KernelPath.qmvThreadgroupLUT, .qmmSimdgroup8x8] {
                    let tgBytes = MACaQVQV2DispatchPolicy.threadgroupMemoryBytes(
                        for: layout, path: path, lutF32: lutF32
                    )
                    #expect(tgBytes > 0 && tgBytes <= MACaQVQV2DispatchPolicy.maxThreadgroupMemoryBytes)
                }
            }
        }
        Self.assertFallbackEdgeCases(gpuCtx: gpuCtx)
        try Self.assertTinyNAdmittedAndParity(gpuCtx: gpuCtx)
    }

    @Test("DJ-22 64-bit byte-offset safety admits >4GiB MoE and dense shapes via ulong offsets, rejects UInt64/grid overflow, and passes V2 shader audit (#1801)")
    func offset64BitSafetyAndShaderAudit() throws {
        let moeCtx = MACaQVQV2ExecutionContext(workload: .gather(experts: 256, batch: 8), isGPU: true)
        let moeLarge = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 16, outDim: 4096, inDim: 8192, groupSize: 64, context: moeCtx
        )
        #expect(moeLarge.path == .qmmSimdgroup8x8)
        #expect(moeLarge.kernelName == MACaQVQV2DispatchPolicy.gatherQmmKernelName)
        #expect(moeLarge.offsets.requires64BitOffsets && moeLarge.offsets.uses64BitOffsets)
        #expect(!moeLarge.offsets.overflows64Bit && moeLarge.offsets.maxByteOffset == 4_294_967_296)
        #expect(moeLarge.nativeKernelStatus.contains("offsets64=true"))

        let denseCtx = MACaQVQV2ExecutionContext(workload: .dense, isGPU: true)
        let denseLarge = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 1, outDim: 524_288, inDim: 16_384, groupSize: 64, context: denseCtx
        )
        #expect(denseLarge.path == .qmvThreadgroupLUT && denseLarge.offsets.requires64BitOffsets)
        #expect(!denseLarge.offsets.overflows64Bit && denseLarge.offsets.maxByteOffset == 4_294_967_296)

        let denseByteOverflow = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 1 << 31, outDim: 64, inDim: 1 << 31, groupSize: 64, context: denseCtx
        )
        #expect(denseByteOverflow.path == .dequantFallback && denseByteOverflow.fallbackReason == .offsetOverflow)
        #expect(denseByteOverflow.offsets.overflows64Bit)

        let gatherElemOverflow = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 1, outDim: 1 << 24, inDim: 1 << 24, groupSize: 64,
            context: MACaQVQV2ExecutionContext(workload: .gather(experts: 1 << 24, batch: 1), isGPU: true)
        )
        #expect(gatherElemOverflow.path == .dequantFallback && gatherElemOverflow.fallbackReason == .offsetOverflow)

        let gridOverflow = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 1 << 16, outDim: 16, inDim: 64, groupSize: 64,
            context: MACaQVQV2ExecutionContext(workload: .gather(experts: 1, batch: 1 << 20), isGPU: true)
        )
        #expect(gridOverflow.path == .dequantFallback && gridOverflow.fallbackReason == .gridOverflow)

        let audit = VectorCodebookMetal.auditV2Kernel64BitOffsets()
        #expect(audit.passed && audit.uses64BitOffsets && audit.unsafe32BitPatternsFound.isEmpty)
        #expect(audit.kernelsAudited.count == 4)

        let registry = NativeKernelStatusRegistry()
        VectorCodebookMetal.recordDispatchTelemetry(moeLarge, registry: registry)
        let okLine = VectorCodebookMetal.v2NativeKernelStatus(registry: registry)
        #expect(okLine.contains("hits=1") && okLine.contains("fallbacks=0") && okLine.contains("offsets64=true"))
        VectorCodebookMetal.recordDispatchTelemetry(denseByteOverflow, registry: registry)
        let fbLine = VectorCodebookMetal.v2NativeKernelStatus(registry: registry)
        #expect(fbLine.contains("fallbacks=1") && fbLine.contains("silent_fallback=true") && fbLine.contains("offset_overflow"))
    }
}

private extension W55MACaQVQV2DispatchTests {
    static func assertFallbackEdgeCases(gpuCtx: MACaQVQV2ExecutionContext) {
        let zeroRows = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 0, outDim: 64, inDim: 64, groupSize: 64, context: gpuCtx
        )
        #expect(zeroRows.path == .dequantFallback && zeroRows.fallbackReason == .zeroRows)
        #expect(zeroRows.nativeKernelStatus.hasPrefix("fallback:") && zeroRows.nativeKernelStatus.contains("zero_rows"))

        let negRows = VectorCodebookMetal.dispatchDecision(
            for: .sign4U8, rows: -3, outDim: 64, inDim: 64, groupSize: 64, context: gpuCtx
        )
        #expect(negRows.path == .dequantFallback && negRows.fallbackReason == .zeroRows)

        for badK in [62, 63, 96] {
            let unaligned = VectorCodebookMetal.dispatchDecision(
                for: .sign4U8, rows: 4, outDim: 64, inDim: badK, groupSize: 64, context: gpuCtx
            )
            #expect(unaligned.path == .dequantFallback && unaligned.fallbackReason == .unalignedColumns)
        }
        let zeroOut = VectorCodebookMetal.dispatchDecision(
            for: .singleU8, rows: 4, outDim: 0, inDim: 64, groupSize: 64, context: gpuCtx
        )
        #expect(zeroOut.path == .dequantFallback && zeroOut.fallbackReason == .invalidOutputDim)

        let badGroup = VectorCodebookMetal.dispatchDecision(
            for: .singleU8, rows: 4, outDim: 64, inDim: 96, groupSize: 48, context: gpuCtx
        )
        #expect(badGroup.path == .dequantFallback && badGroup.fallbackReason == .unsupportedGroupSize)

        let legacyV1 = VectorCodebookMetal.dispatchDecision(
            for: .singleU16, rows: 4, outDim: 64, inDim: 64, groupSize: 64, context: gpuCtx
        )
        #expect(legacyV1.path == .dequantFallback && legacyV1.fallbackReason == .legacyV1Layout)

        let hugeRows = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: Int(UInt32.max) + 1, outDim: 64, inDim: 64, groupSize: 64, context: gpuCtx
        )
        #expect(hugeRows.path == .dequantFallback && hugeRows.fallbackReason == .offsetOverflow)

        let cpu = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 1, outDim: 64, inDim: 64, groupSize: 64,
            context: MACaQVQV2ExecutionContext(isGPU: false)
        )
        let disabled = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 1, outDim: 64, inDim: 64, groupSize: 64,
            context: MACaQVQV2ExecutionContext(isGPU: true, envDisabled: true)
        )
        let training = VectorCodebookMetal.dispatchDecision(
            for: .residual2x8, rows: 1, outDim: 64, inDim: 64, groupSize: 64,
            context: MACaQVQV2ExecutionContext(isGPU: true, training: true)
        )
        #expect(cpu.fallbackReason == .cpuDevice && disabled.fallbackReason == .envDisabled && training.fallbackReason == .trainingMode)
    }

    static func assertTinyNAdmittedAndParity(gpuCtx: MACaQVQV2ExecutionContext) throws {
        for tinyN in [1, 2, 3] {
            let qmv = VectorCodebookMetal.dispatchDecision(
                for: .sign4U8, rows: 1, outDim: tinyN, inDim: 64, groupSize: 64, context: gpuCtx
            )
            let qmm = VectorCodebookMetal.dispatchDecision(
                for: .sign4U8, rows: 8, outDim: tinyN, inDim: 64, groupSize: 64, context: gpuCtx
            )
            #expect(qmv.path == .qmvThreadgroupLUT && qmv.tiles.nTiles == 1)
            #expect(qmm.path == .qmmSimdgroup8x8 && qmm.tiles.nTiles == 1)

            let weights = try makeDenseWeights(
                outputs: tinyN, columns: 64, groupSize: 64, layout: .sign4U8, dtype: .float16
            )
            let wDecision = VectorCodebookMetal.dispatchDecision(for: weights, rows: 8)
            let liveDefault = VectorCodebookMetal.dispatchDecision(
                for: .sign4U8, rows: 8, outDim: tinyN, inDim: 64, groupSize: 64
            )
            #expect(wDecision.path == liveDefault.path)
            let denseRef = try VectorCodebookV2Codec.dequantize(weights, dtype: .float32)
            for m in [1, 8] {
                let x = detMatrix(rows: m, cols: 64).asType(.float16)
                let gpu = VectorCodebookMetal.matmulV2(x, weights: weights, training: false)
                let ref = MLX.matmul(x.asType(.float32), denseRef.T)
                eval(gpu, ref)
                #expect(gpu.shape == [m, tinyN])
                #expect(abs(gpu.asType(.float32) - ref).max().item(Float.self) <= 2.5e-2)
            }
        }
        let malformed = VectorCodebookV2Weights(
            codes: MLXArray.zeros([6], dtype: .uint32),
            scales: MLXArray.ones([1, 1], dtype: .float16),
            codebook: sampleCodebook(layout: .sign4U8, dtype: .float16),
            groupSize: 64,
            columns: 64,
            layout: .sign4U8
        )
        let badRank = VectorCodebookMetal.dispatchDecision(for: malformed, rows: 4)
        #expect(badRank.path == .dequantFallback && badRank.fallbackReason == .shapeMismatch)
    }

    static func assertSingleMParity(
        weights: VectorCodebookV2Weights,
        denseRef: MLXArray,
        rows: Int,
        decision: MACaQVQV2DispatchDecision,
        verifyGPUHits: Bool
    ) throws {
        let dtype = weights.scales.dtype
        let tol = tolerance(for: dtype)
        let x = detMatrix(rows: rows, cols: weights.columns).asType(dtype)
        let registry = NativeKernelStatusRegistry()
        let gpu = VectorCodebookV2Dispatch.withStatusRegistry(registry) {
            VectorCodebookMetal.matmulV2(x, weights: weights, training: false)
        }
        let ref = MLX.matmul(x.asType(.float32), denseRef.T)
        eval(gpu, ref)
        #expect(gpu.shape == [rows, weights.codes.dim(0)] && gpu.dtype == dtype)
        let vals = gpu.asType(.float32).asArray(Float.self)
        #expect(vals.allSatisfy { $0.isFinite })
        let gap = abs(gpu.asType(.float32) - ref).max().item(Float.self)
        #expect(gap <= tol, "\(weights.layout.rawValue) \(dtype) M=\(rows) gap=\(gap)")
        if verifyGPUHits {
            let entry = try #require(registry.snapshot().kernels.first { $0.name == decision.kernelName })
            #expect(entry.hitCount == 1 && entry.fallbackCount == 0 && entry.uses64BitOffsets)
            let statusLine = VectorCodebookMetal.v2NativeKernelStatus(registry: registry)
            #expect(statusLine.contains("silent_fallback=false") && statusLine.contains("offsets64=true"))
        }
    }
}

private extension W55MACaQVQV2DispatchTests {
    static func assertDirectLayerParity(
        layer: MACaQQuantizedLinear,
        inDim: Int,
        outDim: Int
    ) throws {
        let denseW = layer.unrotatedDenseWeight()
        for m in multiMRows {
            let x = detMatrix(rows: m, cols: inDim).asType(.float32)
            layer.useVectorCodebookKernel = true
            let gpuY = layer(x).asType(.float32)
            layer.useVectorCodebookKernel = false
            let refY = layer(x).asType(.float32)
            let baseDense = MLX.matmul(x, denseW.T)
            let denseY = layer.bias.map { baseDense + $0.asType(.float32) } ?? baseDense
            eval(gpuY, refY, denseY)
            #expect(gpuY.shape == [m, outDim])
            #expect(abs(gpuY - refY).max().item(Float.self) <= 2e-3)
            #expect(abs(gpuY - denseY).max().item(Float.self) <= 1e-2)
        }
    }

    static func makeQuantizedV2Layer(
        from linear: Linear,
        layout: MACaQVQLayout
    ) throws -> MACaQQuantizedLinear {
        let cols = linear.shape.1
        let rotatedW = MACaQMath.rotateBlocks(linear.weight.asType(.float32), blockSize: 64)
        let codebook = sampleCodebook(layout: layout, dtype: .float32)
        let quantized = try VectorCodebookV2Codec.quantize(
            rotatedW, codebook: codebook, groupSize: 64, layout: layout
        )
        var spec = MACaQLayerSpec(bits: layout.indexBitWidth, groupSize: 64, mode: .affine, hadamardBlock: 64)
        spec.codebookSize = 256
        spec.vqLayout = layout
        spec.numCodebooks = layout.numCodebooks
        spec.vqSignBits = layout.isSigned ? 4 : nil
        spec.hasBias = linear.bias != nil
        return MACaQQuantizedLinear(
            packed: MACaQPackedWeights(
                weight: quantized.codes, scales: quantized.scales, codebook: quantized.codebook
            ),
            bias: linear.bias,
            preScale: MLXArray.ones([cols], dtype: .float32),
            spec: spec
        )
    }

    static func detMatrix(rows: Int, cols: Int) -> MLXArray {
        let vals = (0 ..< rows * cols).map { i in sin(Float(i * 19 + 7) * 0.023) * 0.25 + 0.02 }
        return MLXArray(vals, [rows, cols])
    }

    static func sampleCodebook(layout: MACaQVQLayout, dtype: DType) -> MLXArray {
        switch layout {
        case .residual2x8:
            let vals = (0 ..< 2 * 256 * 4).map { i in
                let scale: Float = i < 1024 ? 0.75 : 0.35
                return sin(Float(i * 11 + 3) * 0.037) * scale
            }
            return MLXArray(vals, [2, 256, 4]).asType(dtype)
        case .sign4U8:
            let vals = (0 ..< 256 * 4).map { i in abs(cos(Float(i * 13 + 5) * 0.041) * 0.85) + 0.05 }
            return MLXArray(vals, [256, 4]).asType(dtype)
        case .singleU8:
            let vals = (0 ..< 256 * 4).map { i in cos(Float(i * 13 + 5) * 0.041) * 0.85 }
            return MLXArray(vals, [256, 4]).asType(dtype)
        case .dim2U8:
            let vals = (0 ..< 256 * 2).map { i in cos(Float(i * 17 + 1) * 0.053) * 0.85 }
            return MLXArray(vals, [256, 2]).asType(dtype)
        case .sign4U9:
            let vals = (0 ..< 512 * 4).map { i in abs(sin(Float(i * 7 + 9) * 0.029) * 0.85) + 0.05 }
            return MLXArray(vals, [512, 4]).asType(dtype)
        case .singleU16:
            let vals = (0 ..< 64 * 4).map { i in cos(Float(i * 11 + 3) * 0.031) * 0.8 }
            return MLXArray(vals, [64, 4]).asType(dtype)
        }
    }

    static func makeDenseWeights(
        outputs: Int,
        columns: Int,
        groupSize: Int,
        layout: MACaQVQLayout,
        dtype: DType
    ) throws -> VectorCodebookV2Weights {
        let dense = detMatrix(rows: outputs, cols: columns)
        let cb = sampleCodebook(layout: layout, dtype: dtype)
        let quantized = try VectorCodebookV2Codec.quantize(
            dense, codebook: cb, groupSize: groupSize, layout: layout
        )
        return VectorCodebookV2Weights(
            codes: quantized.codes,
            scales: quantized.scales.asType(dtype),
            codebook: quantized.codebook.asType(dtype),
            groupSize: groupSize,
            columns: columns,
            layout: layout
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
}
