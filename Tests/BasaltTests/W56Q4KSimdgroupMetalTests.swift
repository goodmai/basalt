import BasaltCore
import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing

@Suite("W56Q4KSimdgroupMetalTests", .serialized)
struct W56Q4KSimdgroupMetalTests {
    @Test("Q4KDispatchPolicy selects expected variants across M=0,1,2,8,16,32,64 and GPU families")
    func dispatchPolicyAcrossRowRegimes() throws {
        let zeroM = Q4KDispatchPolicy.select(Q4KDispatchRequest(rows: 0, outputs: 64, columns: 256))
        #expect(zeroM.variant == .fallbackDequantMatmul)
        #expect(zeroM.fallbackReason == .invalidDimensions)

        let zeroN = Q4KDispatchPolicy.select(Q4KDispatchRequest(rows: 1, outputs: 0, columns: 256))
        #expect(zeroN.variant == .fallbackDequantMatmul)
        #expect(zeroN.fallbackReason == .invalidDimensions)

        let m1Apple9BF16 = Q4KDispatchPolicy.select(
            Q4KDispatchRequest(rows: 1, outputs: 6_656, columns: 6_656, precision: .bfloat16, gpuFamily: .apple9)
        )
        #expect(m1Apple9BF16.variant == .decodeM1SimdgroupBF16)
        let m1Plan = try #require(m1Apple9BF16.plan)
        #expect(m1Plan.grid.rowTile == 1 && m1Plan.grid.threadgroupSize == 128)

        let m1Apple10BF16 = Q4KDispatchPolicy.select(
            Q4KDispatchRequest(rows: 1, outputs: 256, columns: 256, precision: .bfloat16, gpuFamily: .apple10)
        )
        #expect(m1Apple10BF16.variant == .decodeM1SimdgroupBF16)

        let m1Apple8BF16 = Q4KDispatchPolicy.select(
            Q4KDispatchRequest(rows: 1, outputs: 256, columns: 256, precision: .bfloat16, gpuFamily: .apple8)
        )
        #expect(m1Apple8BF16.variant == .decodeM1Scalar)

        let m1Apple9FP16 = Q4KDispatchPolicy.select(
            Q4KDispatchRequest(rows: 1, outputs: 256, columns: 256, precision: .float16, gpuFamily: .apple9)
        )
        #expect(m1Apple9FP16.variant == .decodeM1Scalar)

        for (rows, expectedTile) in [(2, 4), (8, 8), (16, 8), (32, 8)] {
            let decision = Q4KDispatchPolicy.select(
                Q4KDispatchRequest(rows: rows, outputs: 512, columns: 512, precision: .bfloat16, gpuFamily: .apple9)
            )
            #expect(decision.variant == .batchedMatrixRowsQMM)
            let plan = try #require(decision.plan)
            #expect(plan.grid.rowTile == expectedTile)
            #expect(plan.grid.threadgroupMemoryBytes <= Q4KDispatchPolicy.maxThreadgroupMemoryBytes)
        }

        let m64 = Q4KDispatchPolicy.select(Q4KDispatchRequest(rows: 64, outputs: 512, columns: 512))
        #expect(m64.variant == .fallbackDequantMatmul)
        #expect(m64.fallbackReason == .rowsAboveQMMCeiling)

        let cpuReq = Q4KDispatchRequest(rows: 1, outputs: 256, columns: 256).withGPUAvailable(false)
        #expect(Q4KDispatchPolicy.select(cpuReq).fallbackReason == .nonGPUDevice)
    }

    @Test("Q4KDispatchPolicy rejects unaligned K and admits >4 GiB 64-bit UInt64 byte offsets safely (DJ-22)")
    func dispatchPolicyAlignmentAnd64BitOffsets() throws {
        for badK in [1, 128, 255, 257, 300] {
            let res = Q4KDispatchPolicy.select(Q4KDispatchRequest(rows: 4, outputs: 64, columns: badK))
            #expect(res.variant == .fallbackDequantMatmul)
            #expect(res.fallbackReason == .unalignedK)
        }

        let moeReq = Q4KDispatchRequest(
            rows: 16,
            outputs: 6_656,
            columns: 19_968,
            precision: .bfloat16,
            gpuFamily: .apple9,
            expertCount: 128
        )
        let decision = Q4KDispatchPolicy.select(moeReq)
        #expect(decision.variant == .batchedMatrixRowsQMM)
        let plan = try #require(decision.plan)
        let expectedRowBytes = UInt64(19_968 / 256) * 144
        let expectedMatrixBytes = UInt64(6_656) * expectedRowBytes
        let expectedTotalBytes = UInt64(128) * expectedMatrixBytes
        #expect(plan.strides.rowByteStride == expectedRowBytes)
        #expect(plan.strides.matrixByteStride == expectedMatrixBytes)
        #expect(plan.strides.totalWeightBytes == expectedTotalBytes)
        #expect(plan.requires64BitOffsets && expectedTotalBytes > UInt64(UInt32.max))

        let highOffset = try #require(
            plan.strides.checkedBlockByteOffset(expertIndex: 100, outputRow: 6_655, blockIndex: 77)
        )
        #expect(highOffset > UInt64(UInt32.max) && highOffset < expectedTotalBytes)
        #expect(plan.strides.checkedBlockByteOffset(expertIndex: 128, outputRow: 0, blockIndex: 0) == nil)
        #expect(plan.strides.checkedBlockByteOffset(expertIndex: 0, outputRow: 6_656, blockIndex: 0) == nil)
        #expect(plan.strides.checkedBlockByteOffset(expertIndex: 0, outputRow: 0, blockIndex: 78) == nil)

        let overflowBytes = Q4KDispatchRequest(
            rows: 1, outputs: 6_656, columns: 19_968, expertCount: Int.max
        )
        #expect(Q4KDispatchPolicy.select(overflowBytes).fallbackReason == .byteOffsetOverflow)

        let overflowGrid = Q4KDispatchRequest(rows: 1, outputs: Int(Int32.max) + 1, columns: 256)
        #expect(Q4KDispatchPolicy.select(overflowGrid).fallbackReason == .gridOverflow)
    }

    @Test("GlimmerCPUEmbedOffloadPolicy computes exact 24GB Mac UMA residency savings and refuses tied/over-ceiling cases")
    func glimmer30BCPUEmbedUMASavingsOn24GBMac() throws {
        let table = GlimmerCPUEmbedTableSpec.museGlimmer30BBF16
        let exactBytes = try #require(
            GlimmerCPUEmbedOffloadPolicy.tableBytes(vocabSize: table.vocabSize, hiddenSize: table.hiddenSize, elementBytes: 2)
        )
        #expect(exactBytes == 1_572_864_000)

        let residentWithoutEmbed: UInt64 = 19_500_000_000
        let offload = try #require(
            GlimmerCPUEmbedOffloadPolicy.evaluateUMASavings(
                table: table,
                totalUMABytes: GlimmerCPUEmbedOffloadPolicy.mac24GBTotalBytes,
                residentWithoutEmbedBytes: residentWithoutEmbed
            )
        )
        #expect(offload.shouldOffload && offload.savedUMABytes == 1_572_864_000)
        #expect(abs(offload.savedUMAMiB - 1_500.0) < 1e-6)
        #expect(offload.projectedWiredBytes == residentWithoutEmbed && offload.projectedWiredBytes <= offload.wiredCeilingBytes)

        let fitsOnGPU = try #require(
            GlimmerCPUEmbedOffloadPolicy.evaluateUMASavings(
                table: table,
                totalUMABytes: GlimmerCPUEmbedOffloadPolicy.mac24GBTotalBytes,
                residentWithoutEmbedBytes: 10_000_000_000
            )
        )
        #expect(!fitsOnGPU.shouldOffload && fitsOnGPU.savedUMABytes == 0)

        let tiedTable = GlimmerCPUEmbedTableSpec(
            vocabSize: 256_000, hiddenSize: 3_072, elementBytes: 2, tieWordEmbeddings: true
        )
        let tiedRefused = GlimmerCPUEmbedOffloadPolicy.evaluateUMASavings(
            table: tiedTable,
            totalUMABytes: GlimmerCPUEmbedOffloadPolicy.mac24GBTotalBytes,
            residentWithoutEmbedBytes: residentWithoutEmbed
        )
        #expect(tiedRefused == nil)
    }

    @Test("GlimmerCPUEmbedOffloadPolicy validates row-gather bounds fail-closed across negative, OOV, and valid token IDs")
    func glimmer30BCPUEmbedRowGatherBoundsFailClosed() {
        let table = GlimmerCPUEmbedTableSpec.museGlimmer30BBF16
        let gatherValid = GlimmerCPUEmbedOffloadPolicy.validateRowGather(
            tokenIds: [0, 17, 255_999],
            vocabSize: table.vocabSize,
            hiddenSize: table.hiddenSize,
            elementBytes: 2
        )
        switch gatherValid {
        case .success(let validated):
            #expect(validated.rowBytes == 6_144)
            #expect(validated.rowByteOffsets == [0, 17 * 6_144, 255_999 * 6_144])
            #expect(validated.totalGatherBytes == 3 * 6_144)
        case .failure(let err):
            Issue.record("Expected valid row gather, got \(err)")
        }

        let gatherNegative = GlimmerCPUEmbedOffloadPolicy.validateRowGather(
            tokenIds: [4, -1, 9],
            vocabSize: table.vocabSize,
            hiddenSize: table.hiddenSize
        )
        #expect(gatherNegative == .failure(.tokenOutOfBounds(position: 1, tokenId: -1, vocabSize: 256_000)))

        let gatherOOV = GlimmerCPUEmbedOffloadPolicy.validateRowGather(
            tokenIds: [0, 256_000],
            vocabSize: table.vocabSize,
            hiddenSize: table.hiddenSize
        )
        #expect(gatherOOV == .failure(.tokenOutOfBounds(position: 1, tokenId: 256_000, vocabSize: 256_000)))
        #expect(GlimmerCPUEmbedOffloadPolicy.checkedRowByteOffset(tokenId: 256_000, vocabSize: 256_000, rowBytes: 6_144) == nil)
    }
}

extension W56Q4KSimdgroupMetalTests {
    @Test("Static MSL auditor approves built-in Q4_K shaders and rejects 32-bit offsets, divergent barriers, and bad bounds")
    func staticMSLAuditorPositiveAndNegative() {
        let builtIn = Q4KMatrixRowsQMMKernel.auditBuiltInShaders()
        #expect(builtIn.decodeM1.isPassed, "decodeM1 violations: \(builtIn.decodeM1.violations)")
        #expect(builtIn.matrixRowsQMM.isPassed, "matrixRowsQMM violations: \(builtIn.matrixRowsQMM.violations)")

        let bad32Bit = """
            device const uchar* blk = w + uint(n) * 144u;
            """
        let r32 = Q4KMSLAuditor.audit(source: bad32Bit, threadgroupSize: 128, threadgroupMemoryBytes: 0)
        #expect(!r32.isPassed && !r32.uses64BitPointerArithmetic)

        let badBarrier = """
            if (lane == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """
        let rBarrier = Q4KMSLAuditor.audit(source: badBarrier, threadgroupSize: 128, threadgroupMemoryBytes: 0)
        #expect(!rBarrier.isPassed && !rBarrier.noDivergentBarriers)

        let badInlineBarrier = "if (tid < 64u) { threadgroup_barrier(mem_flags::mem_threadgroup); }"
        let rInline = Q4KMSLAuditor.audit(source: badInlineBarrier, threadgroupSize: 128, threadgroupMemoryBytes: 0)
        #expect(!rInline.isPassed && !rInline.noDivergentBarriers)

        let badEarlyReturn = """
            if (row0 >= N) { return; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            """
        let rReturn = Q4KMSLAuditor.audit(source: badEarlyReturn, threadgroupSize: 128, threadgroupMemoryBytes: 0)
        #expect(!rReturn.isPassed && !rReturn.noDivergentBarriers)

        let badBounds = Q4KMSLAuditor.audit(
            source: Q4KMatrixRowsQMMKernel.matrixRowsQMMSource,
            threadgroupSize: 2048,
            threadgroupMemoryBytes: 40_000
        )
        #expect(!badBounds.isPassed && !badBounds.validThreadgroupBounds)
    }

    @Test(
        "Q4KMatrixRowsQMMKernel matches pure CPU Q4_K reference across M=1,4,16 and odd shapes (#228)",
        arguments: [DType.bfloat16, .float16, .float32]
    )
    func metalKernelParityAgainstCPUReference(dtype: DType) throws {
        let outputs = 37
        let columns = 512
        let packedBytes = Self.makeQ4KBlocks(outputs: outputs, columns: columns, seed: 1790)
        let refDequant = try #require(
            Q4KCPUReference.dequantizeMatrix(packedBytes: packedBytes, outputs: outputs, columns: columns)
        )
        let ggufDequant = GGUFDequant.floats(Data(packedBytes), type: .q4K, count: outputs * columns)
        #expect(refDequant == ggufDequant)

        let packed = MLXArray(packedBytes, [outputs, (columns / 256) * 144])
        for rows in [1, 3, 4, 16, 32] {
            let x = Self.makeActivations(rows: rows, columns: columns, dtype: dtype, seed: rows * 31)
            let xF32 = contiguous(x.asType(.float32)).asArray(Float.self)
            let expected = try #require(
                Q4KCPUReference.matmul(
                    activations: xF32,
                    packedBytes: packedBytes,
                    rows: rows,
                    outputs: outputs,
                    columns: columns
                )
            )

            let registry = NativeKernelStatusRegistry()
            let (actual, decision) = try Q4KMatrixRowsQMMKernel.matmul(
                x,
                packedWeights: packed,
                gpuFamily: .apple9,
                registry: registry
            )
            eval(actual)
            try #require(actual.shape == [rows, outputs] && actual.dtype == dtype)
            #expect(MLX.all(MLX.isFinite(actual)).item(Bool.self))

            let actualF32 = contiguous(actual.asType(.float32)).asArray(Float.self)
            var maxAbsDiff: Float = 0
            for idx in 0 ..< expected.count {
                let diff = abs(actualF32[idx] - expected[idx])
                if diff > maxAbsDiff { maxAbsDiff = diff }
            }
            let tolerance: Float = dtype == .bfloat16 ? 1.6e-2 : 2e-3
            #expect(maxAbsDiff < tolerance, "\(dtype) M=\(rows) maxAbsDiff=\(maxAbsDiff)")

            if Device.defaultDevice() == .gpu {
                let expectedVariant: Q4KKernelVariant = rows == 1
                    ? (dtype == .bfloat16 ? .decodeM1SimdgroupBF16 : .decodeM1Scalar)
                    : .batchedMatrixRowsQMM
                #expect(decision.variant == expectedVariant)
                #expect(registry.snapshot().customKernelHits == 1)
                #expect(registry.snapshot().customKernelFallbacks == 0)
            }
        }
    }

    @Test("Q4KMatrixRowsQMMKernel safely falls back on M=0, M=64, and CPU device")
    func fallbackSafetyAcrossBoundaries() throws {
        let outputs = 19
        let columns = 256
        let packedBytes = Self.makeQ4KBlocks(outputs: outputs, columns: columns, seed: 1784)
        let packed = MLXArray(packedBytes, [outputs, 144])

        let emptyX = MLXArray.zeros([0, columns], dtype: .bfloat16)
        let (emptyOut, emptyDec) = try Q4KMatrixRowsQMMKernel.matmul(emptyX, packedWeights: packed)
        #expect(emptyOut.shape == [0, outputs] && emptyDec.fallbackReason == .invalidDimensions)

        let x64 = Self.makeActivations(rows: 64, columns: columns, dtype: .float32, seed: 64)
        let (out64, dec64) = try Q4KMatrixRowsQMMKernel.matmul(x64, packedWeights: packed)
        let ref64 = try Q4KMatrixRowsQMMKernel.referenceMatmul(x64, packedWeights: packed)
        eval(out64, ref64)
        #expect(dec64.variant == .fallbackDequantMatmul && dec64.fallbackReason == .rowsAboveQMMCeiling)
        #expect(out64.shape == [64, outputs] && MLX.all(MLX.isFinite(out64)).item(Bool.self))
        #expect(abs(out64 - ref64).max().item(Float.self) < 1e-4)

        let x4 = Self.makeActivations(rows: 4, columns: columns, dtype: .bfloat16, seed: 4)
        let (cpuOut, cpuDec) = try Device.withDefaultDevice(.cpu) {
            try Q4KMatrixRowsQMMKernel.matmul(x4, packedWeights: packed)
        }
        eval(cpuOut)
        #expect(cpuDec.variant == .fallbackDequantMatmul && cpuDec.fallbackReason == .nonGPUDevice)
        #expect(cpuOut.shape == [4, outputs] && MLX.all(MLX.isFinite(cpuOut)).item(Bool.self))
    }

    @Test("TinyModel.make(.museGlimmerText) forward produces finite matched sequential/batch logits and valid gather bounds (#228)")
    func tinyMuseGlimmerTextForwardCheck() throws {
        let model = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        model.train(false)

        let tokenIds: [Int32] = [3, 17, 42, 88]
        let gatherCheck = GlimmerCPUEmbedOffloadPolicy.validateRowGather(
            tokenIds: tokenIds.map(Int.init),
            vocabSize: model.configuration.vocabularySize,
            hiddenSize: model.configuration.hiddenSize
        )
        switch gatherCheck {
        case .success(let validated):
            #expect(validated.rowByteOffsets.count == tokenIds.count)
        case .failure(let err):
            Issue.record("Expected valid TinyModel gather, got \(err)")
        }

        let batchCache = try model.newCache(parameters: nil)
        let batchLogits = model(MLXArray(tokenIds).reshaped(1, tokenIds.count), cache: batchCache)

        let seqCache = try model.newCache(parameters: nil)
        var stepLogits: [MLXArray] = []
        stepLogits.reserveCapacity(tokenIds.count)
        for token in tokenIds {
            stepLogits.append(model(MLXArray([token]).reshaped(1, 1), cache: seqCache))
        }
        let seqLogits = concatenated(stepLogits, axis: 1)
        eval(batchLogits, seqLogits)

        try #require(batchLogits.shape == [1, tokenIds.count, model.configuration.vocabularySize])
        try #require(seqLogits.shape == batchLogits.shape)
        try Self.checkQ4KProjection(batchLogits)
        #expect(MLX.all(MLX.isFinite(batchLogits)).item(Bool.self))
        #expect(MLX.all(MLX.isFinite(seqLogits)).item(Bool.self))
        let maxDiff = abs(batchLogits.asType(.float32) - seqLogits.asType(.float32)).max().item(Float.self)
        #expect(maxDiff < 2e-3, "TinyModel museGlimmerText batch vs sequential maxDiff=\(maxDiff)")
        #expect((batchLogits.argMax(axis: -1) .== seqLogits.argMax(axis: -1)).all().item(Bool.self))
    }
}

extension W56Q4KSimdgroupMetalTests {
    @Test
    func q4kDecodedSizesAndOffsetsRejectIncompleteRanges() throws {
        let block = [UInt8](repeating: 0, count: 145)
        for offset in [-1, 2, Int.max - 1, Int.max] {
            #expect(Q4KCPUReference.unpackScaleMin(subBlock: 0, block: block, offset: offset) == nil)
            #expect(Q4KCPUReference.dequantizeBlock(block, offset: offset) == nil)
        }
        let decoded = try #require(Q4KCPUReference.dequantizeBlock(block, offset: 1))
        #expect(decoded == [Float](repeating: 0, count: 256))
        let truncated = Q4KByteStrides(
            blocksPerRow: 1, rowByteStride: 144, matrixByteStride: 144, totalWeightBytes: 143, outputs: 1, expertCount: 1
        )
        #expect(truncated.checkedExpertByteOffset(expertIndex: 0) == nil)
        #expect(truncated.checkedBlockByteOffset(expertIndex: 0, outputRow: 0, blockIndex: 0) == nil)
        let shortRow = Q4KByteStrides(
            blocksPerRow: 2, rowByteStride: 145, matrixByteStride: 288, totalWeightBytes: 288, outputs: 1, expertCount: 1
        )
        #expect(shortRow.checkedBlockByteOffset(expertIndex: 0, outputRow: 0, blockIndex: 1) == nil)
        #expect(GlimmerCPUEmbedOffloadPolicy.checkedRowByteOffset(
            tokenId: 1, vocabSize: 2, rowBytes: UInt64.max
        ) == nil)
        let grid = Q4KDispatchGrid(gridX: 32, gridY: 4, gridZ: 1, threadgroupX: Int.max, threadgroupY: 4, rowTile: Int.max)
        #expect(grid.threadgroupSize > Q4KDispatchPolicy.maxThreadgroupThreads)
        #expect(grid.threadgroupMemoryBytes > Q4KDispatchPolicy.maxThreadgroupMemoryBytes)
    }

    @Test
    func malformedPacksAndActivationsNeverProduceSyntheticZeros() throws {
        let x = MLXArray.ones([1, 256])
        let valid = MLXArray.zeros([3, 144], dtype: .uint8)
        let short = MLXArray.zeros([3, 143], dtype: .uint8)
        let registry = NativeKernelStatusRegistry()
        #expect(throws: Q4KDispatchFallbackReason.packedByteLengthMismatch) {
            _ = try Q4KMatrixRowsQMMKernel.linear(x, packedWeights: short)
        }
        #expect(throws: Q4KDispatchFallbackReason.invalidDimensions) {
            _ = try Q4KMatrixRowsQMMKernel.referenceMatmul(x, packedWeights: valid.reshaped(-1))
        }
        #expect(throws: Q4KDispatchFallbackReason.unsupportedPrecision) {
            _ = try Q4KMatrixRowsQMMKernel.linear(x.asType(.int32), packedWeights: valid)
        }
        #expect(throws: Q4KDispatchFallbackReason.unalignedK) {
            _ = try Q4KMatrixRowsQMMKernel.linear(MLXArray.ones([1, 257]), packedWeights: valid)
        }
        try Device.withDefaultDevice(.cpu) {
            #expect(throws: Q4KDispatchFallbackReason.packedByteLengthMismatch) {
                _ = try Q4KMatrixRowsQMMKernel.matmul(x, packedWeights: short, registry: registry)
            }
            #expect(registry.snapshot().customKernelFallbacks == 0)
            let (output, decision) = try Q4KMatrixRowsQMMKernel.matmul(x, packedWeights: valid, registry: registry)
            #expect(decision.fallbackReason == .nonGPUDevice)
            #expect(output.asArray(Float.self) == [0, 0, 0])
            #expect(registry.snapshot().customKernelFallbacks == 1)
        }
    }

    private static func checkQ4KProjection(_ logits: MLXArray) throws {
        let inputs = logits.asType(.float32)
        try #require(inputs.dim(-1) == 256)
        let bytes = makeQ4KBlocks(outputs: 17, columns: 256, seed: 1790)
        let packed = MLXArray(bytes, [17, 144])
        let dense = MLXArray(GGUFDequant.floats(Data(bytes), type: .q4K, count: 17 * 256), [17, 256])
        let expected = MLX.matmul(inputs, dense.T)
        let registry = NativeKernelStatusRegistry()
        let (actual, plan) = try Q4KMatrixRowsQMMKernel.matmul(inputs, packedWeights: packed, registry: registry)
        eval(expected, actual)
        try #require(actual.shape == expected.shape)
        #expect(abs(actual - expected).max().item(Float.self) < 2e-3)
        #expect((actual.argMax(axis: -1) .== expected.argMax(axis: -1)).all().item(Bool.self))
        if Device.defaultDevice() == .gpu {
            #expect(plan.variant == .batchedMatrixRowsQMM)
            #expect(registry.snapshot().customKernelHits == 1)
        }
    }

    private static func makeActivations(rows: Int, columns: Int, dtype: DType, seed: Int) -> MLXArray {
        let values = (0 ..< rows * columns).map { idx -> Float in
            let mixed = ((idx &* 19 &+ seed &* 37 &+ idx / 7) % 31) - 15
            return Float(mixed) / 128.0
        }
        return MLXArray(values, [rows, columns]).asType(dtype)
    }

    private static func makeQ4KBlocks(outputs: Int, columns: Int, seed: UInt64) -> [UInt8] {
        let blocks = outputs * (columns / 256)
        var bytes = [UInt8](repeating: 0, count: blocks * 144)
        var state = seed == 0 ? 1 : seed
        func nextByte() -> UInt8 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return UInt8(truncatingIfNeeded: state >> 56)
        }
        for b in 0 ..< blocks {
            let base = b * 144
            let d = Float16(0.002 + Float(nextByte() % 7) * 0.0005).bitPattern
            let dm = Float16(0.001 + Float(nextByte() % 5) * 0.0004).bitPattern
            bytes[base] = UInt8(truncatingIfNeeded: d)
            bytes[base + 1] = UInt8(d >> 8)
            bytes[base + 2] = UInt8(truncatingIfNeeded: dm)
            bytes[base + 3] = UInt8(dm >> 8)
            for s in 4 ..< 16 {
                bytes[base + s] = nextByte()
            }
            for q in 16 ..< 144 {
                bytes[base + q] = nextByte()
            }
        }
        return bytes
    }
}
