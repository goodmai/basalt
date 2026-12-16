import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum UzuTestUtils {
    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let d = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(d)
        return d.item(Float.self)
    }

    static func randomUInt8Array(shape: [Int], seed: UInt64) -> MLXArray {
        let count = shape.reduce(1, *)
        var state = seed ^ 0x9E37_79B9_7F4A_7C15
        let bytes: [UInt8] = (0 ..< count).map { _ in
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= (z >> 31)
            return UInt8(truncatingIfNeeded: z)
        }
        return MLXArray(bytes, shape)
    }

    static func randomUInt32Array(shape: [Int], seed: UInt64) -> MLXArray {
        let count = shape.reduce(1, *)
        var state = seed ^ 0xD6E8_FEB8_6659_FD93
        let words: [UInt32] = (0 ..< count).map { _ in
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= (z >> 31)
            return UInt32(truncatingIfNeeded: z)
        }
        return MLXArray(words, shape)
    }

    static func randomSigns(count: Int, seed: UInt64) -> MLXArray {
        var state = seed ^ 0xA5A5_5A5A_1234_5678
        let signs: [Int32] = (0 ..< count).map { _ in
            state &+= 0x9E37_79B9_7F4A_7C15
            return ((state >> 17) & 1) == 0 ? 1 : -1
        }
        return MLXArray(signs, [count])
    }

    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 5e-3
        default: 2e-2
        }
    }

    static func extractTinyMoELayer(
        family: TinyModel.Family,
        layerIndex: Int
    ) throws -> (model: any LanguageModel, mlpPath: String, mlpLayer: UnaryLayer, weights: UzuMoeDenseWeights, gateWeight: MLXArray) {
        let model = try TinyModel.make(family)
        model.train(false)
        let layer = try #require(MLXInferenceEngine.decoderLayer(layerIndex, in: model))
        let mlpPath = "\(layer.path).mlp"
        let mlpMod = try #require(model.namedModules().first { $0.0 == mlpPath }?.1 as? UnaryLayer)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let gateW = try #require(flat["\(mlpPath).gate.weight"])
        let gProj = try #require(flat["\(mlpPath).switch_mlp.gate_proj.weight"])
        let uProj = try #require(flat["\(mlpPath).switch_mlp.up_proj.weight"])
        let dProj = try #require(flat["\(mlpPath).switch_mlp.down_proj.weight"])
        let shared: UzuMoeSharedExpertWeights?
        if let sg = flat["\(mlpPath).shared_expert.gate_proj.weight"],
           let su = flat["\(mlpPath).shared_expert.up_proj.weight"],
           let sd = flat["\(mlpPath).shared_expert.down_proj.weight"] {
            shared = UzuMoeSharedExpertWeights(
                gateWeight: sg,
                upWeight: su,
                downWeight: sd,
                routerGateWeight: flat["\(mlpPath).shared_expert_gate.weight"]
            )
        } else {
            shared = nil
        }
        let moeWeights = UzuMoeDenseWeights(
            gateWeight: gProj, upWeight: uProj, downWeight: dProj, shared: shared
        )
        return (model, mlpPath, mlpMod, moeWeights, gateW)
    }
}

@Suite("Uzu ActivationTransform and TrellisTransform Metal Kernel Parity")
struct UzuActivationTransformTests {
    @Test("FP RHT input/output transform matches stock MLX across dtypes and Hadamard widths",
          arguments: [0, 32, 64, 128])
    func fpTransformParity(hadamardSize: Int) throws {
        let elems = hadamardSize == 0 ? 33 : 256
        for dtype in [DType.float32, .float16, .bfloat16] {
            let (x, factors, bias) = withRandomState(MLXRandom.RandomState(seed: UInt64(hadamardSize + 11))) {
                (
                    (MLXRandom.normal([3, elems]) * Float(0.5)).asType(dtype),
                    UzuTestUtils.randomSigns(count: elems, seed: UInt64(elems + 3)),
                    (MLXRandom.normal([elems]) * Float(0.1)).asType(dtype)
                )
            }
            for op in [UzuActivationTransformOp.inputRht, .outputRht] {
                let gpu = UzuActivationTransformKernel.transformFP(
                    x, rhtFactors: factors, bias: bias, op: op, hadamardSize: hadamardSize, useMetal: true
                )
                let ref = UzuActivationTransformKernel.referenceTransformFP(
                    x, rhtFactors: factors, bias: bias, op: op, hadamardSize: hadamardSize
                )
                let diff = UzuTestUtils.maxAbsDiff(gpu, ref)
                #expect(diff <= UzuTestUtils.tolerance(for: dtype))
            }
        }
    }

    @Test("Quantize and QuantizeWithGroupSums match reference across nibble grouping and Hadamard widths",
          arguments: [false, true])
    func quantizeAndGroupSumsParity(groupedByNibble: Bool) throws {
        let x = withRandomState(MLXRandom.RandomState(seed: 1467)) {
            (MLXRandom.normal([4, 256]) * Float(1.5)).asType(.bfloat16)
        }
        let factors = UzuTestUtils.randomSigns(count: 256, seed: 42)
        let config = UzuActivationTransformConfig(
            op: .quantizeWithGroupSums,
            hadamardSize: 128,
            groupedByWeightNibble: groupedByNibble,
            activationScaleGroupSize: 32,
            sumGroupSize: 64
        )
        let gpu = UzuActivationTransformKernel.quantize(x, rhtFactors: factors, config: config, useMetal: true)
        let ref = UzuActivationTransformKernel.referenceQuantize(x, rhtFactors: factors, config: config)
        eval(gpu.quantized, gpu.scales, ref.quantized, ref.scales)
        let qDiff = UzuTestUtils.maxAbsDiff(gpu.quantized, ref.quantized)
        #expect(qDiff <= 1.0)
        #expect(UzuTestUtils.maxAbsDiff(gpu.scales, ref.scales) < 1e-5)
        let gpuSums = try #require(gpu.groupSums)
        let refSums = try #require(ref.groupSums)
        #expect(UzuTestUtils.maxAbsDiff(gpuSums, refSums) <= Float(64))
    }

    @Test("PackHalf matches reference layout for W2 (G=128) and W4 (G=32, 64) including odd batch")
    func packHalfParity() throws {
        let configs = [
            UzuActivationTransformConfig(op: .packHalf, hadamardSize: 32, sumGroupSize: 32, weightBits: 4),
            UzuActivationTransformConfig(op: .packHalf, hadamardSize: 64, sumGroupSize: 64, weightBits: 4),
            UzuActivationTransformConfig(op: .packHalf, hadamardSize: 128, sumGroupSize: 128, weightBits: 2),
        ]
        for (idx, cfg) in configs.enumerated() {
            let batch = idx == 0 ? 3 : 2
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(900 + idx))) {
                (MLXRandom.normal([batch, 256]) * Float(0.75)).asType(.float16)
            }
            let factors = UzuTestUtils.randomSigns(count: 256, seed: UInt64(700 + idx))
            let gpu = UzuActivationTransformKernel.packHalf(x, rhtFactors: factors, config: cfg, useMetal: true)
            let ref = UzuActivationTransformKernel.referencePackHalf(x, rhtFactors: factors, config: cfg)
            eval(gpu, ref)
            #expect(gpu.shape == ref.shape)
            let gpuWords = gpu.asArray(UInt32.self)
            let refWords = ref.asArray(UInt32.self)
            let sumsOff = 32 * (cfg.sumGroupSize / 8)
            let groupWords = sumsOff + 16
            for idxW in 0 ..< gpuWords.count {
                if (idxW % groupWords) < sumsOff {
                    #expect(gpuWords[idxW] == refWords[idxW])
                } else {
                    let g = Float(bitPattern: gpuWords[idxW])
                    let r = Float(bitPattern: refWords[idxW])
                    #expect(abs(g - r) <= 5e-4)
                }
            }
        }
    }

    @Test("TrellisTransform matches Kronecker WHT+Mixing+Int8 reference on H=512, 1024, 1536 and TinyModel width=64",
          arguments: [64, 512, 1024, 1536])
    func trellisTransformParity(dimension: Int) throws {
        let hSize = dimension & -dimension
        let mixDim = dimension / hSize
        let x = withRandomState(MLXRandom.RandomState(seed: UInt64(dimension + 5))) {
            (MLXRandom.normal([3, dimension]) * Float(0.6)).asType(.bfloat16)
        }
        let factors = UzuTestUtils.randomSigns(count: dimension, seed: UInt64(dimension + 19))
        let mixing = withRandomState(MLXRandom.RandomState(seed: UInt64(mixDim + 7))) {
            (MLXRandom.normal([mixDim, mixDim]) * Float(0.5)).asType(.float32)
        }
        let gpu = UzuActivationTransformKernel.trellisTransform(x, rhtFactors: factors, mixing: mixing, useMetal: true)
        let ref = UzuActivationTransformKernel.referenceTrellisTransform(x, rhtFactors: factors, mixing: mixing)
        eval(gpu.activations, gpu.columnGroupSums, gpu.scales, ref.activations, ref.columnGroupSums, ref.scales)
        #expect(UzuTestUtils.maxAbsDiff(gpu.scales, ref.scales) < 5e-3)
        #expect(UzuTestUtils.maxAbsDiff(gpu.activations, ref.activations) <= 2.0)
        let cgDiff = UzuTestUtils.maxAbsDiff(gpu.columnGroupSums, ref.columnGroupSums)
        #expect(cgDiff <= Float(dimension) * 0.05)
    }
}

@Suite("Uzu Trellis Decode, Gather, and Prefill GEMM Metal Kernel Parity")
struct UzuTrellisGemmTests {
    private static func makeInputs(
        m: Int, n: Int, k: Int, format: UzuTrellisFormat, seed: UInt64
    ) -> UzuTrellisGemmInputs {
        let xRaw = withRandomState(MLXRandom.RandomState(seed: seed)) {
            (MLXRandom.normal([m, k]) * Float(0.4)).asType(.bfloat16)
        }
        let factors = UzuTestUtils.randomSigns(count: k, seed: seed &+ 1)
        let hSize = k & -k
        let mixDim = k / hSize
        let mixing = MLXArray.eye(mixDim, dtype: .float32)
        let transformed = UzuActivationTransformKernel.trellisTransform(
            xRaw, rhtFactors: factors, mixing: mixing, useMetal: true
        )
        let rbytes = format.rowBytes(k: k)
        let codes = UzuTestUtils.randomUInt8Array(shape: [n, rbytes], seed: seed &+ 2)
        let rowScales = withRandomState(MLXRandom.RandomState(seed: seed &+ 3)) {
            (MLXRandom.uniform(low: Float(0.05), high: Float(0.25), [n], dtype: .float32))
        }
        let codebook = UzuTrellisGemmCodebook(scale: 0.125, offsets: SIMD4<Float>(0.02, -0.01, 0.03, -0.02))
        let spec = UzuTrellisSpec(format: format, codebook: codebook)
        return UzuTrellisGemmInputs(
            transform: transformed, codes: codes, rowScales: rowScales, spec: spec
        )
    }

    @Test("Trellis decode matches reference across vector widths, transition bits, restart modes, and odd N",
          arguments: [1, 3, 7])
    func trellisDecodeParity(batch: Int) throws {
        let formats = [
            UzuTrellisFormat(vectorWidth: 4, transitionBits: 4, restartColumns: 64),
            UzuTrellisFormat(vectorWidth: 2, transitionBits: 4, restartColumns: 0),
            UzuTrellisFormat(vectorWidth: 2, transitionBits: 8, restartColumns: 64),
            UzuTrellisFormat(vectorWidth: 2, transitionBits: 10, restartColumns: 0),
        ]
        for (idx, fmt) in formats.enumerated() {
            let n = idx.isMultiple(of: 2) ? 33 : 64
            let k = 128
            let inputs = Self.makeInputs(m: batch, n: n, k: k, format: fmt, seed: UInt64(100 + idx * 17 + batch))
            let gpu = UzuTrellisGemmKernels.decode(inputs, outputDType: .float32, useMetal: true)
            let ref = UzuTrellisGemmKernels.referenceMatmul(inputs, outputDType: .float32)
            #expect(UzuTestUtils.maxAbsDiff(gpu, ref) < 1e-3)
        }
    }

    @Test("Trellis gather matches reference including out-of-window zero masking")
    func trellisGatherParity() throws {
        let fmt = UzuTrellisFormat(vectorWidth: 2, transitionBits: 4, restartColumns: 0)
        let inputs = Self.makeInputs(m: 4, n: 24, k: 64, format: fmt, seed: 505)
        let indices = MLXArray([
            Int32(2), 5, 10, 20, 23, 30,
            0, 1, 15, 25, 4, 18,
            3, 7, 11, 19, 22, 2,
            1, 8, 12, 16, 21, 99,
        ], [4, 6])
        let gpu = UzuTrellisGemmKernels.gather(
            inputs, indices: indices, firstRow: 2, rowCount: 20, outputDType: .float32, useMetal: true
        )
        let ref = UzuTrellisGemmKernels.referenceGather(
            inputs, indices: indices, firstRow: 2, rowCount: 20, outputDType: .float32
        )
        #expect(UzuTestUtils.maxAbsDiff(gpu, ref) < 1e-3)
    }

    @Test("Trellis prefill GEMM matches reference for non-tile-aligned shapes with and without split-K",
          arguments: [1, 2])
    func trellisPrefillParity(partitions: Int) throws {
        let fmt = UzuTrellisFormat(vectorWidth: 4, transitionBits: 8, restartColumns: 64)
        let inputs = Self.makeInputs(m: 33, n: 35, k: 128, format: fmt, seed: UInt64(808 + partitions))
        let gpu = UzuTrellisGemmKernels.matmul(
            inputs, partitionCount: partitions, outputDType: .bfloat16, useMetal: true
        )
        let ref = UzuTrellisGemmKernels.referenceMatmul(inputs, outputDType: .bfloat16)
        #expect(UzuTestUtils.maxAbsDiff(gpu, ref) <= 2.5e-2)
    }
}

@Suite("Uzu Staged MoE Prepare, Bucketing, and TinyModel Parity")
struct UzuStagedMoEKernelTests {
    @Test("MoePrepareRouter and MoePrepareExperts match reference layouts")
    func moePrepareLayoutsParity() throws {
        let routerW = withRandomState(MLXRandom.RandomState(seed: 31)) {
            MLXRandom.normal([8, 256]).asType(.bfloat16)
        }
        let gpuRouter = UzuStagedMoEKernel.prepareRouterWeights(routerW, useMetal: true)
        let refRouter = UzuStagedMoEKernel.referencePrepareRouterWeights(routerW)
        eval(gpuRouter, refRouter)
        #expect(UzuTestUtils.maxAbsDiff(gpuRouter, refRouter) == 0)

        let expertW = UzuTestUtils.randomUInt32Array(shape: [4, 32, 16], seed: 32)
        for packInt8 in [false, true] {
            let gpuExp = UzuStagedMoEKernel.prepareExpertWeights(expertW, packInt8: packInt8, useMetal: true)
            let refExp = UzuStagedMoEKernel.referencePrepareExpertWeights(expertW, packInt8: packInt8)
            eval(gpuExp, refExp)
            #expect(gpuExp.asArray(UInt32.self) == refExp.asArray(UInt32.self))
        }
    }

    @Test("GPU token-to-expert bucketing matches reference across all routing modes and edge logits",
          arguments: UzuMoeRoutingMode.allCases)
    func bucketTokensParity(mode: UzuMoeRoutingMode) throws {
        let logits = withRandomState(MLXRandom.RandomState(seed: UInt64(mode.rawValue + 71))) {
            MLXRandom.normal([7, 12], dtype: .float32)
        }
        let bias = withRandomState(MLXRandom.RandomState(seed: 99)) {
            MLXRandom.normal([12], dtype: .float32) * Float(0.2)
        }
        let cfg = UzuMoeRouterConfig(
            topK: 3, routingMode: mode, normTopkProb: true, weightScale: 1.5, chunkSize: 2
        )
        let gpu = UzuStagedMoEKernel.bucketTokens(logits: logits, expertBias: bias, config: cfg, useMetal: true)
        let ref = UzuStagedMoEKernel.referenceBucketTokens(logits: logits, expertBias: bias, config: cfg)
        eval(
            gpu.expertIds, gpu.expertScores, gpu.expertCounts, gpu.expertOffsets, gpu.bucketedPairs,
            gpu.chunkTable.chunkCount, gpu.chunkTable.chunks,
            ref.expertIds, ref.expertScores, ref.expertCounts, ref.expertOffsets, ref.bucketedPairs,
            ref.chunkTable.chunkCount, ref.chunkTable.chunks
        )
        #expect(gpu.expertIds.asArray(Int32.self) == ref.expertIds.asArray(Int32.self))
        #expect(gpu.expertCounts.asArray(UInt32.self) == ref.expertCounts.asArray(UInt32.self))
        #expect(gpu.expertOffsets.asArray(UInt32.self) == ref.expertOffsets.asArray(UInt32.self))
        #expect(gpu.bucketedPairs.asArray(UInt32.self) == ref.bucketedPairs.asArray(UInt32.self))
        let gpuChunkCnt = Int(gpu.chunkTable.chunkCount.asArray(UInt32.self)[0])
        let refChunkCnt = Int(ref.chunkTable.chunkCount.asArray(UInt32.self)[0])
        #expect(gpuChunkCnt == refChunkCnt)
        #expect(UzuTestUtils.maxAbsDiff(gpu.expertScores, ref.expertScores) < 1e-5)
    }

    @Test("TinyModel.make(.qwen35Moe) and TinyModel.make(.qwen4Moe) staged MoE execution matches stock MoE block (#228)",
          arguments: [TinyModel.Family.qwen35Moe, TinyModel.Family.qwen4Moe])
    func tinyModelStagedMoEParity(family: TinyModel.Family) throws {
        let extracted = try UzuTestUtils.extractTinyMoELayer(family: family, layerIndex: 0)
        let hiddenDim = extracted.gateWeight.dim(1)
        let x = withRandomState(MLXRandom.RandomState(seed: family == .qwen35Moe ? 350 : 400)) {
            (MLXRandom.normal([1, 9, hiddenDim]) * Float(0.35)).asType(.bfloat16)
        }
        let stockOut = extracted.mlpLayer(x)
        let logits = MLX.matmul(x, extracted.gateWeight.T)
        let cfg = UzuMoeRouterConfig(topK: 2, routingMode: .softmax, normTopkProb: true, weightScale: 1.0, chunkSize: 4)
        let plan = UzuStagedMoEKernel.bucketTokens(logits: logits, config: cfg, useMetal: true)
        let stagedOut = UzuStagedMoEKernel.stagedForwardDense(x, plan: plan, weights: extracted.weights, useMetal: true)
        let refOut = UzuStagedMoEKernel.referenceForwardDense(x, plan: plan, weights: extracted.weights)
        eval(stockOut, stagedOut, refOut)
        #expect(UzuTestUtils.maxAbsDiff(stagedOut, refOut) < 2e-2)
        #expect(UzuTestUtils.maxAbsDiff(stagedOut, stockOut) < 2.5e-2)
    }

    @Test("Staged MoE prefill multi-chunk execution matches reference on 35 tokens")
    func stagedMoEMultiChunkPrefillParity() throws {
        let x = withRandomState(MLXRandom.RandomState(seed: 1205)) {
            (MLXRandom.normal([35, 64]) * Float(0.25)).asType(.float16)
        }
        let gateLogits = withRandomState(MLXRandom.RandomState(seed: 1206)) {
            MLXRandom.normal([35, 8], dtype: .float32)
        }
        let w = withRandomState(MLXRandom.RandomState(seed: 1207)) {
            UzuMoeDenseWeights(
                gateWeight: (MLXRandom.normal([8, 32, 64]) * Float(0.2)).asType(.float16),
                upWeight: (MLXRandom.normal([8, 32, 64]) * Float(0.2)).asType(.float16),
                downWeight: (MLXRandom.normal([8, 64, 32]) * Float(0.2)).asType(.float16)
            )
        }
        let cfg = UzuMoeRouterConfig(topK: 2, routingMode: .softmax, normTopkProb: true, weightScale: 1.0, chunkSize: 8)
        let plan = UzuStagedMoEKernel.bucketTokens(logits: gateLogits, config: cfg, useMetal: true)
        let gpu = UzuStagedMoEKernel.stagedForwardDense(x, plan: plan, weights: w, useMetal: true)
        let ref = UzuStagedMoEKernel.referenceForwardDense(x, plan: plan, weights: w)
        #expect(UzuTestUtils.maxAbsDiff(gpu, ref) < 1e-2)
    }
}

@Suite("Uzu Layout Prepare InterleavedRows and GemmBLayout Parity")
struct UzuLayoutPrepareTests {
    @Test("PrepareInterleavedRows matches reference and round-trips through unpackInterleavedRows")
    func interleavedRowsParityAndRoundtrip() throws {
        for (rows, words) in [(32, 16), (64, 33)] {
            let weights = UzuTestUtils.randomUInt32Array(shape: [rows, words], seed: UInt64(rows * 100 + words))
            let gpuPacked = UzuLayoutPrepareKernel.prepareInterleavedRows(weights, useMetal: true)
            let refPacked = UzuLayoutPrepareKernel.referencePrepareInterleavedRows(weights)
            let unpacked = UzuLayoutPrepareKernel.unpackInterleavedRows(gpuPacked, useMetal: true)
            eval(weights, gpuPacked, refPacked, unpacked)
            #expect(gpuPacked.asArray(UInt32.self) == refPacked.asArray(UInt32.self))
            #expect(unpacked.asArray(UInt32.self) == weights.asArray(UInt32.self))
            let sampleWord = gpuPacked.asArray(UInt32.self)[
                UzuLayoutPrepareKernel.interleavedWordIndex(row: 19, word: 7, rowWords: words)
            ]
            let expectedWord = weights.asArray(UInt32.self)[19 * words + 7]
            #expect(sampleWord == expectedWord)
        }
    }

    @Test("GemmPrepareBLayout matches reference for W2, W4, and W8 MXU tiled layouts",
          arguments: [2, 4, 8])
    func gemmPrepareBLayoutParity(bits: Int) throws {
        let rows = bits == 2 ? 32 : 64
        let rowWords = bits == 4 ? 12 : 16
        let weights = UzuTestUtils.randomUInt32Array(shape: [rows, rowWords], seed: UInt64(bits * 77))
        let gpu = UzuLayoutPrepareKernel.prepareGemmBLayout(weights, bits: bits, useMetal: true)
        let ref = UzuLayoutPrepareKernel.referencePrepareGemmBLayout(weights, bits: bits)
        eval(gpu, ref)
        #expect(gpu.shape == weights.shape)
        #expect(gpu.asArray(UInt32.self) == ref.asArray(UInt32.self))
    }
}
