import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("FP8 Paged KV, KIVI 2-Bit Codec & PTQ Recipes", .serialized)
struct FP8KIVIAndPTQRecipesTests {
    private static func deterministicGaussian(_ count: Int, seed: UInt64, outlierEvery: Int = 0, outlierValue: Float = 0) -> [Float] {
        var state = seed
        func nextUniform() -> Double {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z = z ^ (z >> 31)
            return max(Double(z >> 11) / 9_007_199_254_740_992.0, 1e-12)
        }
        var out = [Float](repeating: 0, count: count)
        var i = 0
        while i < count {
            let u1 = nextUniform()
            let u2 = nextUniform()
            let r = sqrt(-2.0 * log(u1))
            let theta = 2.0 * Double.pi * u2
            out[i] = Float(r * cos(theta))
            if i + 1 < count { out[i + 1] = Float(r * sin(theta)) }
            i += 2
        }
        if outlierEvery > 0 {
            for idx in stride(from: 0, to: count, by: outlierEvery) {
                out[idx] = outlierValue
            }
        }
        return out
    }

    @Test("KIVI 2-bit pack and unpack preserve arbitrary code counts")
    func kiviPackUnpackRoundTrip() {
        let codes: [UInt8] = [0, 1, 2, 3, 3, 2, 1, 0, 2, 3, 1, 0, 3]
        let packed = KIVI2BitKVCodec.pack2Bit(codes)
        #expect(packed.count == 4)
        let unpacked = KIVI2BitKVCodec.unpack2Bit(packed, count: codes.count)
        #expect(unpacked == codes)
    }

    @Test("KIVI per-channel K and per-token V preserve residual window verbatim and achieve positive asymmetric SNR")
    func kiviEncodeDecodeKeysAndValues() throws {
        let seqLen = 36
        let headDim = 13
        let residualWindow = 4
        var keys = Self.deterministicGaussian(seqLen * headDim, seed: 101)
        for t in 0 ..< seqLen {
            keys[t * headDim + 0] += 8.0
        }
        for precision in [KIVIScalePrecision.fp16, .fp32] {
            let cfg = KIVI2BitConfig(precision: precision, residualWindowSize: residualWindow)
            let encK = try KIVI2BitKVCodec.encodeKeys(keys, seqLen: seqLen, headDim: headDim, config: cfg)
            #expect(encK.perChannel)
            #expect(encK.quantizedTokens == 32)
            #expect(encK.residualTokens == 4)
            let decK = KIVI2BitKVCodec.decodeKeys(encK)
            #expect(decK.count == keys.count)
            for idx in (32 * headDim) ..< keys.count {
                #expect(decK[idx] == keys[idx])
            }
            let snrK = KIVI2BitKVCodec.computeSNRDB(original: keys, reconstructed: decK)
            #expect(snrK > 9.0)
            let ratioK = KIVI2BitKVCodec.compressionRatio(encoded: encK, baselineBytesPerElement: 2)
            #expect(ratioK > 0 && ratioK < 0.45)

            let encV = try KIVI2BitKVCodec.encodeValues(keys, seqLen: seqLen, headDim: headDim, config: cfg)
            #expect(!encV.perChannel)
            let decV = KIVI2BitKVCodec.decodeValues(encV)
            for idx in (32 * headDim) ..< keys.count {
                #expect(decV[idx] == keys[idx])
            }
            let snrV = KIVI2BitKVCodec.computeSNRDB(original: keys, reconstructed: decV)
            #expect(snrV > 6.0)
        }
    }

    @Test("KIVI handles constant lanes, full residual window, and empty sequences without NaN")
    func kiviEdgeCases() throws {
        let constant = [Float](repeating: 3.5, count: 16)
        let encConst = try KIVI2BitKVCodec.encodeKeys(constant, seqLen: 4, headDim: 4)
        let decConst = KIVI2BitKVCodec.decodeKeys(encConst)
        #expect(decConst.allSatisfy { $0.isFinite && abs($0 - 3.5) < 1e-3 })

        let fullRes = try KIVI2BitKVCodec.encodeValues(constant, seqLen: 4, headDim: 4, config: KIVI2BitConfig(residualWindowSize: 10))
        #expect(fullRes.quantizedTokens == 0)
        #expect(fullRes.residualTokens == 4)
        #expect(KIVI2BitKVCodec.decodeValues(fullRes) == constant)

        let empty = try KIVI2BitKVCodec.encodeKeys([], seqLen: 0, headDim: 8)
        #expect(empty.totalTokens == 0)
        #expect(KIVI2BitKVCodec.decodeKeys(empty).isEmpty)
    }

    @Test("AutoRound strictly reduces MSE versus naive RTN on Gaussian matrix with outliers")
    func autoRoundBeatsNaiveRTN() throws {
        let rows = 4
        let cols = 64
        let weights = Self.deterministicGaussian(rows * cols, seed: 202, outlierEvery: 64, outlierValue: 4.5)
        let params = PTQGroupParams(bits: 3, groupSize: 64, iterations: 40, learningRate: 0.05, minClipFactor: 0.25)
        let first = try AutoRoundRecipeCore.optimize(weights: weights, rows: rows, cols: cols, params: params)
        let second = try AutoRoundRecipeCore.optimize(weights: weights, rows: rows, cols: cols, params: params)
        #expect(first == second)
        #expect(first.mse < first.baselineMSE)
        let firstFinite = first.quantized.allSatisfy(\.isFinite)
        #expect(firstFinite)

        let calib = Self.deterministicGaussian(8 * cols, seed: 203)
        let actAware = try AutoRoundRecipeCore.optimize(
            weights: weights,
            rows: rows,
            cols: cols,
            params: params,
            calibrationInputs: calib
        )
        #expect(actAware.mse <= actAware.baselineMSE)
        let actAwareFinite = actAware.quantized.allSatisfy(\.isFinite)
        #expect(actAwareFinite)
    }

    @Test("OmniQuant LWC strictly reduces MSE versus naive RTN on Gaussian matrix with outliers")
    func omniQuantLWCBeatsNaiveRTN() throws {
        let rows = 4
        let cols = 64
        let weights = Self.deterministicGaussian(rows * cols, seed: 303, outlierEvery: 64, outlierValue: 4.8)
        let params = PTQGroupParams(bits: 3, groupSize: 64, iterations: 40, learningRate: 0.05, minClipFactor: 0.25)
        let first = try OmniQuantRecipeCore.optimizeLWC(weights: weights, rows: rows, cols: cols, params: params)
        let second = try OmniQuantRecipeCore.optimizeLWC(weights: weights, rows: rows, cols: cols, params: params)
        #expect(first == second)
        #expect(first.mse < first.baselineMSE)
        #expect(first.scales.allSatisfy { $0 >= 0 && $0.isFinite })
    }

    @Test("SpinQuant Cayley transform guarantees exact orthogonality and suppresses spiked channel outliers")
    func spinQuantOrthogonalityAndOutlierSuppression() throws {
        for dim in [8, 16, 33] {
            let rot = try SpinQuantRecipeCore.deterministicRotation(dim: dim, seed: 404 + UInt64(dim))
            let err = SpinQuantRecipeCore.orthogonalityError(rot, dim: dim)
            #expect(err < 1e-5)
        }

        let rows = 8
        let cols = 16
        var weights = Self.deterministicGaussian(rows * cols, seed: 505)
        for r in 0 ..< rows {
            weights[r * cols] = 12.0 * (r.isMultiple(of: 2) ? 1.0 : -1.0)
        }
        let rawMax = weights.map { abs($0) }.max() ?? 0
        let rawFrob = sqrt(weights.reduce(0.0) { $0 + Double($1) * Double($1) })

        let optRot = try SpinQuantRecipeCore.optimizeCayleyRotation(weights: weights, rows: rows, cols: cols, steps: 16, learningRate: 0.25)
        #expect(SpinQuantRecipeCore.orthogonalityError(optRot, dim: cols) < 1e-5)
        let rotated = try SpinQuantRecipeCore.rotateWeights(weights: weights, rows: rows, cols: cols, rotation: optRot)
        let rotMax = rotated.map { abs($0) }.max() ?? 0
        let rotFrob = sqrt(rotated.reduce(0.0) { $0 + Double($1) * Double($1) })
        #expect(rotMax < rawMax * 0.7)
        #expect(abs(rotFrob - rawFrob) < 1e-3)
    }
}

extension FP8KIVIAndPTQRecipesTests {
    @Test("FP8 E4M3FN and E5M2 pure-ALU encode and decode match OCP boundary values")
    func fp8EncodeDecodeBoundaries() {
        #expect(FP8PagedKVMetaKernels.e4m3fnToFloat(0x00) == 0.0)
        #expect(FP8PagedKVMetaKernels.e4m3fnToFloat(0x01) == 1.0 / 512.0)
        #expect(FP8PagedKVMetaKernels.e4m3fnToFloat(0x7E) == 448.0)
        #expect(FP8PagedKVMetaKernels.e4m3fnToFloat(0xFE) == -448.0)
        #expect(FP8PagedKVMetaKernels.e4m3fnToFloat(0x7F).isNaN)
        #expect(FP8PagedKVMetaKernels.e4m3fnToFloat(0xFF).isNaN)
        #expect(FP8PagedKVMetaKernels.e4m3fnToFloat(FP8PagedKVMetaKernels.floatToE4M3FN(1.5)) == 1.5)
        #expect(FP8PagedKVMetaKernels.e4m3fnToFloat(FP8PagedKVMetaKernels.floatToE4M3FN(1000.0)) == 448.0)

        #expect(FP8PagedKVMetaKernels.e5m2ToFloat(0x00) == 0.0)
        #expect(FP8PagedKVMetaKernels.e5m2ToFloat(0x7B) == 57_344.0)
        #expect(FP8PagedKVMetaKernels.e5m2ToFloat(0xFB) == -57_344.0)
        #expect(FP8PagedKVMetaKernels.e5m2ToFloat(0x7C) == .infinity)
        #expect(FP8PagedKVMetaKernels.e5m2ToFloat(0xFC) == -.infinity)
        #expect(FP8PagedKVMetaKernels.e5m2ToFloat(0x7E).isNaN)
        #expect(FP8PagedKVMetaKernels.e5m2ToFloat(FP8PagedKVMetaKernels.floatToE5M2(-1.5)) == -1.5)
        #expect(FP8PagedKVMetaKernels.e5m2ToFloat(FP8PagedKVMetaKernels.floatToE5M2(90_000.0)) == 57_344.0)
    }

    @Test("Metal FP8 E4M3FN and E5M2 paged KV decode SDPA matches exact FP32 reference across GQA, odd dims, and zero lengths")
    func metalFP8PagedSDPAParity() throws {
        let status = FP8PagedKVMetaKernels.nativeKernelStatus()
        #expect(!status.reason.isEmpty)
        let key = MLXRandom.key(777)
        let (batch, numHeads, numKVHeads, numBlocks, blockSize, maxBlocks) = (3, 4, 2, 10, 4, 4)
        for headDim in [33, 64] {
            let kKeys = MLXRandom.split(key: key, into: 3)
            let q = MLXRandom.normal([batch, numHeads, headDim], key: kKeys[0]).asType(.float32)
            let kRaw = MLXRandom.normal([numBlocks, blockSize, numKVHeads, headDim], key: kKeys[1]).asArray(Float.self)
            let vRaw = MLXRandom.normal([numBlocks, blockSize, numKVHeads, headDim], key: kKeys[2]).asArray(Float.self)
            let scale = 1.0 / sqrt(Float(headDim))
            let blockTables = MLXArray(
                [Int32]([
                    9, 3, 1, 0,
                    7, 2, 5, 4,
                    8, 6, 0, 2,
                ]),
                [batch, maxBlocks]
            )
            let seqLens = MLXArray([Int32]([0, 5, 13]), [batch])
            for format in FP8KVFormat.allCases {
                let kBytes = kRaw.map { FP8PagedKVMetaKernels.encodeFP8($0, format: format) }
                let vBytes = vRaw.map { FP8PagedKVMetaKernels.encodeFP8($0, format: format) }
                let scaleShape = [numBlocks, blockSize, numKVHeads]
                let kScales = MLXArray([Float](repeating: 0.5, count: numBlocks * blockSize * numKVHeads), scaleShape)
                let vScales = MLXArray([Float](repeating: 0.75, count: numBlocks * blockSize * numKVHeads), scaleShape)
                let cache = FP8PagedKVCacheView(
                    keys: FP8KVPlane(pool: MLXArray(kBytes, [numBlocks, blockSize, numKVHeads, headDim]), scales: kScales),
                    values: FP8KVPlane(pool: MLXArray(vBytes, [numBlocks, blockSize, numKVHeads, headDim]), scales: vScales),
                    blockTables: blockTables,
                    seqLens: seqLens,
                    format: format
                )
                let ref = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: q, cache: cache, scale: scale)
                let actual = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: q, cache: cache, scale: scale))
                let refArr = ref.asArray(Float.self)
                let actArr = actual.asArray(Float.self)
                let actFinite = actArr.allSatisfy(\.isFinite)
                #expect(actFinite)
                let zeroRowEnd = numHeads * headDim
                for idx in 0 ..< zeroRowEnd {
                    #expect(actArr[idx] == 0.0)
                }
                let maxDiff = zip(refArr, actArr).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
                #expect(maxDiff < 1e-4)
            }
        }
    }

    @Test("FP8 paged KV validates scale shapes, direct E5M2 RNE midpoint, and Cayley Int.max overflow")
    func r2SafetyAndMidpointChecks() {
        #expect(FP8PagedKVMetaKernels.floatToE5M2(Float(1.125).nextUp) == 0x3D)
        #expect(FP8PagedKVMetaKernels.floatToE5M2(Float(1.125)) == 0x3C)
        #expect(throws: BasaltError.self) {
            _ = try SpinQuantRecipeCore.cayleyOrthogonalMatrix(skewA: [], dim: Int.max)
        }
        #expect(throws: BasaltError.self) {
            _ = try SpinQuantRecipeCore.skewSymmetricMatrix(dim: Int.max, seed: 1)
        }
        #expect(SpinQuantRecipeCore.orthogonalityError([], dim: Int.max) == .infinity)
        #expect(throws: BasaltError.self) {
            _ = try AutoRoundRecipeCore.optimize(weights: [], rows: Int.max, cols: 2)
        }
        #expect(throws: BasaltError.self) {
            _ = try OmniQuantRecipeCore.optimizeLWC(weights: [], rows: Int.max, cols: 2)
        }
        let badPlane = FP8KVPlane(pool: MLXArray.zeros([1, 2, 1, 8], dtype: .uint8), scales: MLXArray.ones([1, 1, 1], dtype: .float32))
        let badCache = FP8PagedKVCacheView(
            keys: badPlane,
            values: badPlane,
            blockTables: MLXArray([0] as [Int32], [1, 1]),
            seqLens: MLXArray([2] as [Int32], [1]),
            format: .e4m3fn
        )
        let q = MLXArray.zeros([1, 1, 8], dtype: .float32)
        #expect(!FP8PagedKVMetaKernels.supportsMetalKernel(q: q, cache: badCache))
        #expect(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: q, cache: badCache, scale: 1.0) == nil)
        let gqaBadPlane = FP8KVPlane(pool: MLXArray.zeros([1, 1, 2, 32], dtype: .uint8), scales: MLXArray.ones([1, 1, 2], dtype: .float32))
        let gqaBadCache = FP8PagedKVCacheView(
            keys: gqaBadPlane,
            values: gqaBadPlane,
            blockTables: MLXArray([0] as [Int32], [1, 1]),
            seqLens: MLXArray([1] as [Int32], [1]),
            format: .e4m3fn
        )
        let qGQA = MLXArray.zeros([1, 1, 32], dtype: .float32)
        #expect(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: qGQA, cache: gqaBadCache, scale: 1.0) == nil)
    }
}
