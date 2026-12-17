import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Uzu ShortConv, FusedNormLogit, EmbeddingPooling and Vision Metal kernels parity (#1467, #228)", .serialized)
struct UzuMetalOpsVisionKernelsTests {
    private static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32))
        eval(diff)
        return diff.max().item(Float.self)
    }

    private static func assertFinite(_ x: MLXArray, label: String) {
        let bad = (isNaN(x.asType(.float32)) .|| isInf(x.asType(.float32))).any()
        eval(bad)
        #expect(!bad.item(Bool.self), "\(label) produced NaN or Inf")
    }

    private static func tolerance(for dtype: DType, base: Float = 1e-4) -> Float {
        switch dtype {
        case .float32: base
        case .float16: max(base, 5e-3)
        case .bfloat16: max(base, 2e-2)
        default: base
        }
    }

    @Test(
        "ShortConv decode, prefill and rolling ring-state match stock reference across odd and standard shapes",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func shortConvDecodePrefillAndRingParity(dtype: DType) {
        let tol = Self.tolerance(for: dtype, base: 1e-4)
        for modelDim in [3, 7, 17, 64] {
            let key = MLXRandom.key(UInt64(146700 + modelDim))
            let weight = (MLXRandom.normal([modelDim, 4], key: key) * Float(0.2)).asType(dtype)
            let bias = (MLXRandom.normal([modelDim], key: MLXRandom.key(UInt64(146710 + modelDim))) * Float(0.1)).asType(dtype)
            let inProj = (MLXRandom.normal([2, 5, 3 * modelDim], key: MLXRandom.key(UInt64(146720 + modelDim))) * Float(0.5)).asType(dtype)
            let initState = (MLXRandom.normal([2, modelDim, 3], key: MLXRandom.key(UInt64(146730 + modelDim))) * Float(0.3)).asType(dtype)
            let cfg = UzuShortConvConfig(kernelSize: 4)

            let prefillOut = UzuShortConvKernel.prefill(inProj: inProj, weight: weight, bias: bias, state: initState, config: cfg)
            let refPrefill = UzuShortConvKernel.referenceShortConv(inProj: inProj, weight: weight, bias: bias, state: initState, config: cfg)
            eval(prefillOut.output, prefillOut.nextState, refPrefill.output, refPrefill.nextState)
            #expect(Self.maxAbsDiff(prefillOut.output, refPrefill.output) < tol)
            #expect(Self.maxAbsDiff(prefillOut.nextState, refPrefill.nextState) < tol)

            let stepIn = inProj[0..., 0 ..< 1, 0...]
            let decOut = UzuShortConvKernel.decode(inProj: stepIn, weight: weight, bias: bias, state: initState, config: cfg)
            let refDec = UzuShortConvKernel.referenceShortConv(inProj: stepIn, weight: weight, bias: bias, state: initState, config: cfg)
            eval(decOut.output, decOut.nextState, refDec.output, refDec.nextState)
            #expect(Self.maxAbsDiff(decOut.output, refDec.output) < tol)
            #expect(Self.maxAbsDiff(decOut.nextState, refDec.nextState) < tol)
        }

        let seqIn = (MLXRandom.normal([6, 3 * 16], key: MLXRandom.key(146755)) * Float(0.5)).asType(dtype)
        let w = (MLXRandom.normal([16, 4], key: MLXRandom.key(146756)) * Float(0.2)).asType(dtype)
        let refFull = UzuShortConvKernel.prefill(
            inProj: seqIn, weight: w, bias: nil, state: nil, config: UzuShortConvConfig(kernelSize: 4)
        )
        var ringState = MLXArray.zeros([16, 3], dtype: dtype)
        var ringOutputs: [MLXArray] = []
        for t in 0 ..< 6 {
            let stepCfg = UzuShortConvConfig(kernelSize: 4, ringOffset: t % 3)
            let step = UzuShortConvKernel.decodeRing(
                inProj: seqIn[t ..< (t + 1), 0...], weight: w, bias: nil, ringState: ringState, config: stepCfg
            )
            ringState = step.nextState
            ringOutputs.append(step.output)
        }
        let stitched = concatenated(ringOutputs, axis: 0)
        eval(stitched, refFull.output)
        #expect(Self.maxAbsDiff(stitched, refFull.output) < tol)
    }

    @Test(
        "SeparableCausalConv matches stock MLX reference across group sizes, dtypes and odd channel counts",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func separableCausalConvParity(dtype: DType) {
        let tol = Self.tolerance(for: dtype, base: 1e-4)
        for (dim, groupSize, seqLen) in [(7, 1, 5), (17, 17, 9), (64, 8, 12)] {
            let kSize = 4
            let numGroups = dim / groupSize
            let x = (MLXRandom.normal([2, seqLen, dim], key: MLXRandom.key(UInt64(146800 + dim))) * Float(0.4)).asType(dtype)
            let deltas = (MLXRandom.normal([2, seqLen, kSize * numGroups], key: MLXRandom.key(UInt64(146810 + dim))) * Float(0.2)).asType(dtype)
            let w = (MLXRandom.normal([dim, kSize], key: MLXRandom.key(UInt64(146820 + dim))) * Float(0.3)).asType(dtype)
            let b = (MLXRandom.normal([dim], key: MLXRandom.key(UInt64(146830 + dim))) * Float(0.1)).asType(dtype)

            let gpu = UzuShortConvKernel.separableCausalConv(
                input: x, coefficientDeltas: deltas, weight: w, bias: b, groupSize: groupSize
            )
            let ref = UzuShortConvKernel.referenceSeparableCausalConv(
                input: x, coefficientDeltas: deltas, weight: w, bias: b, groupSize: groupSize
            )
            eval(gpu, ref)
            #expect(gpu.shape == ref.shape)
            #expect(Self.maxAbsDiff(gpu, ref) < tol)
        }
    }

    @Test(
        "FusedNormLogit norm, residual shortcut, Hadamard transform, bias/scale and logit soft-cap match stock reference",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func fusedNormAndLogitTransformParity(dtype: DType) {
        let tol = Self.tolerance(for: dtype, base: 2e-4)
        for dim in [3, 7, 33, 65, 129] {
            let x = (MLXRandom.normal([3, dim], key: MLXRandom.key(UInt64(146900 + dim))) * Float(0.8)).asType(dtype)
            let sc = (MLXRandom.normal([3, dim], key: MLXRandom.key(UInt64(146910 + dim))) * Float(0.4)).asType(dtype)
            let scales = (MLXRandom.normal([3, dim], key: MLXRandom.key(UInt64(146920 + dim))) * Float(0.5)).asType(dtype)
            let biases = (MLXRandom.normal([3, dim], key: MLXRandom.key(UInt64(146930 + dim))) * Float(0.2)).asType(dtype)

            for subtractMean in [false, true] {
                for fullLayer in [true, false] {
                    let cfg = UzuNormConfig(
                        epsilon: 1e-5, scaleOffset: 1.0, subtractMean: subtractMean,
                        fullLayer: fullLayer, layout: UzuNormLayout(residualAdd: true, mixtureSize: 3)
                    )
                    let gpu = UzuFusedNormLogitKernel.norm(x, scales: scales, biases: biases, shortcut: sc, config: cfg)
                    let ref = UzuFusedNormLogitKernel.referenceNorm(x, scales: scales, biases: biases, shortcut: sc, config: cfg)
                    eval(gpu.normalized, ref.normalized)
                    #expect(Self.maxAbsDiff(gpu.normalized, ref.normalized) < tol)
                    if let gs = gpu.shortcut, let rs = ref.shortcut {
                        eval(gs, rs)
                        #expect(Self.maxAbsDiff(gs, rs) < tol)
                    }
                }
            }
        }

        let hFactors = MLXArray((0 ..< 64).map { Int32(($0 % 2 == 0) ? 1 : -1) })
        let xH = MLXRandom.normal([4, 64], key: MLXRandom.key(146950)).asType(dtype)
        let scH = (MLXRandom.normal([64], key: MLXRandom.key(146951)) * Float(0.5)).asType(dtype)
        let hCfg = UzuNormConfig(epsilon: 1e-6, subtractMean: false, layout: UzuNormLayout(hadamardSize: 64))
        let gpuH = UzuFusedNormLogitKernel.norm(xH, scales: scH, hadamardFactors: hFactors, config: hCfg)
        let refH = UzuFusedNormLogitKernel.referenceNorm(xH, scales: scH, hadamardFactors: hFactors, config: hCfg)
        eval(gpuH.normalized, refH.normalized)
        #expect(Self.maxAbsDiff(gpuH.normalized, refH.normalized) < tol)

        let biasSmall = MLXRandom.normal([7], key: MLXRandom.key(146960)).asType(dtype)
        let xSmall = MLXRandom.normal([3, 7], key: MLXRandom.key(146961)).asType(dtype)
        let addB = UzuFusedNormLogitKernel.addBias(xSmall, bias: biasSmall)
        let refB = UzuFusedNormLogitKernel.referenceAddBias(xSmall, bias: biasSmall)
        let addBS = UzuFusedNormLogitKernel.addBiasAndScale(xSmall, bias: biasSmall, scale: 0.75)
        let refBS = UzuFusedNormLogitKernel.referenceAddBiasAndScale(xSmall, bias: biasSmall, scale: 0.75)
        let logCfg = UzuLogitTransformConfig(scale: 1.25, softCap: 30.0)
        let logGPU = UzuFusedNormLogitKernel.transformLogits(xSmall, bias: biasSmall, config: logCfg)
        let logRef = UzuFusedNormLogitKernel.referenceTransformLogits(xSmall, bias: biasSmall, config: logCfg)
        eval(addB, refB, addBS, refBS, logGPU, logRef)
        #expect(Self.maxAbsDiff(addB, refB) < tol)
        #expect(Self.maxAbsDiff(addBS, refBS) < tol)
        #expect(Self.maxAbsDiff(logGPU, logRef) < tol)
    }

    @Test("FusedNormLogit handles zero rows, extreme FP16 65504 soft-cap, non-contiguous inputs and CPU fallback cleanly")
    func fusedNormLogitAdversarialEdgeCases() {
        let zeroRows = MLXArray.zeros([2, 17], dtype: .float16)
        let normedZero = UzuFusedNormLogitKernel.norm(
            zeroRows, config: UzuNormConfig(epsilon: 1e-6, subtractMean: true)
        )
        eval(normedZero.normalized)
        Self.assertFinite(normedZero.normalized, label: "zero-row norm")
        #expect(Self.maxAbsDiff(normedZero.normalized, zeroRows) == 0)

        let extremeLogits = MLXArray([Float(-65504), -1000, -1, 0, 1, 1000, 65504], [1, 7]).asType(.float16)
        let capped = UzuFusedNormLogitKernel.transformLogits(
            extremeLogits, config: UzuLogitTransformConfig(scale: 1.0, softCap: 30.0)
        )
        eval(capped)
        Self.assertFinite(capped, label: "extreme soft-cap")
        let refCap = UzuFusedNormLogitKernel.referenceTransformLogits(
            extremeLogits, config: UzuLogitTransformConfig(scale: 1.0, softCap: 30.0)
        )
        eval(refCap)
        #expect(Self.maxAbsDiff(capped, refCap) < 5e-2)

        let transposed = MLXRandom.normal([8, 4], key: MLXRandom.key(146990)).asType(.float32).transposed(1, 0)
        let normT = UzuFusedNormLogitKernel.norm(transposed)
        let refT = UzuFusedNormLogitKernel.referenceNorm(transposed)
        eval(normT.normalized, refT.normalized)
        #expect(Self.maxAbsDiff(normT.normalized, refT.normalized) < 1e-5)

        let cpuOut = Device.withDefaultDevice(.cpu) {
            UzuFusedNormLogitKernel.transformLogits(
                MLXArray([Float(1), 2, 3], [1, 3]),
                config: UzuLogitTransformConfig(scale: 0.5, softCap: 10.0)
            )
        }
        eval(cpuOut)
        Self.assertFinite(cpuOut, label: "cpu fallback")
    }
}

extension UzuMetalOpsVisionKernelsTests {
    @Test("Embedding lookup (dense, u4/u8/i8/u2 quantized, Hadamard) matches stock reference")
    func embeddingLookupDenseAndQuantizedParity() {
        let denseTable = (MLXRandom.normal([16, 64], key: MLXRandom.key(147000)) * Float(0.3)).asType(.bfloat16)
        let tokenIDs = MLXArray([Int32(0), 3, 15, 20, -1])
        let rowPositions = MLXArray([Int32(2), 5, 1, 7, 12])
        let hFactors = MLXArray((0 ..< 64).map { Int32(($0 % 3 == 0) ? -1 : 1) })
        let embCfg = UzuEmbeddingLookupConfig(
            rowPositions: rowPositions, firstRow: 1, zeroBeyondRows: true, inputScale: 0.5, hadamardSize: 32
        )
        let denseGPU = UzuEmbeddingPoolingKernel.lookupEmbedding(
            tokenIDs: tokenIDs, table: .dense(weights: denseTable), hadamardFactors: hFactors, config: embCfg
        )
        let denseRef = UzuEmbeddingPoolingKernel.referenceLookupEmbedding(
            tokenIDs: tokenIDs, table: .dense(weights: denseTable), hadamardFactors: hFactors, config: embCfg
        )
        eval(denseGPU, denseRef)
        #expect(Self.maxAbsDiff(denseGPU, denseRef) < 2e-2)

        for (bits, signed, method) in [
            (4, false, UzuEmbeddingQuantMethod.scaleBias),
            (4, false, UzuEmbeddingQuantMethod.scaleZeroPoint),
            (8, true, UzuEmbeddingQuantMethod.scaleSymmetric),
            (2, false, UzuEmbeddingQuantMethod.scaleBias),
        ] {
            let dim = 32
            let rowBytes = (dim * bits) / 8
            let packed = MLXArray((0 ..< (8 * rowBytes)).map { UInt8(($0 * 37 + 11) & 0xFF) }, [8, rowBytes])
            let scales = (MLXRandom.uniform(0.05 ..< 0.25, [8, 2], key: MLXRandom.key(UInt64(147010 + bits)))).asType(.float32)
            let biases = (MLXRandom.normal([8, 2], key: MLXRandom.key(UInt64(147020 + bits))) * Float(0.1)).asType(.float32)
            let zpBytes = (2 * bits + 7) / 8
            let zeroPoints = MLXArray((0 ..< (8 * zpBytes)).map { UInt8(($0 + 3) & 0xFF) }, [8, zpBytes])
            let spec = UzuEmbeddingQuantSpec(bits: bits, signed: signed, groupSize: 16, method: method)
            let table = UzuEmbeddingTable.quantized(
                weights: packed, scales: scales, biases: method == .scaleBias ? biases : nil,
                zeroPoints: method == .scaleZeroPoint ? zeroPoints : nil, spec: spec
            )
            let ids = MLXArray([Int32(0), 2, 7, 9])
            let gpuQ = UzuEmbeddingPoolingKernel.lookupEmbedding(tokenIDs: ids, table: table)
            let refQ = UzuEmbeddingPoolingKernel.referenceLookupEmbedding(tokenIDs: ids, table: table)
            eval(gpuQ, refQ)
            #expect(Self.maxAbsDiff(gpuQ, refQ) < 1e-4)
        }
    }

    @Test("Vocab map/gather and mean/last/CLS pooling match reference including all-zero masks")
    func vocabMapGatherAndPoolingParity() {
        let idsToMap = MLXArray([Int32(0), 2, 5, 9, -1])
        let mapping = MLXArray([Int32(10), 11, 12, 13, 14, 15])
        let mappedGPU = UzuEmbeddingPoolingKernel.mapTokenIDs(idsToMap, mapping: mapping, vocabSize: 6)
        let mappedRef = UzuEmbeddingPoolingKernel.referenceMapTokenIDs(idsToMap, mapping: mapping, vocabSize: 6)
        eval(mappedGPU, mappedRef)
        #expect(mappedGPU.asArray(Int32.self) == mappedRef.asArray(Int32.self))

        let packedLogits = MLXRandom.normal([3, 17], key: MLXRandom.key(147050)).asType(.float16)
        let gatherIdx = MLXArray([Int32(4), 0, 16, 2, 19])
        let gatherBias = MLXRandom.normal([5], key: MLXRandom.key(147051)).asType(.float16)
        let gGPU = UzuEmbeddingPoolingKernel.gatherVocabularyLogits(packed: packedLogits, rowPositions: gatherIdx, bias: gatherBias)
        let gRef = UzuEmbeddingPoolingKernel.referenceGatherVocabularyLogits(packed: packedLogits, rowPositions: gatherIdx, bias: gatherBias)
        eval(gGPU, gRef)
        #expect(Self.maxAbsDiff(gGPU, gRef) < 5e-3)

        let hidden = MLXRandom.normal([3, 7, 17], key: MLXRandom.key(147060)).asType(.float16)
        let mask = MLXArray([
            Float(1), 1, 1, 0, 0, 0, 0,
            0, 1, 1, 1, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
        ], [3, 7])
        for mode in [UzuPoolingMode.mean, .last, .cls] {
            let pGPU = UzuEmbeddingPoolingKernel.pool(hidden, mode: mode, attentionMask: mask)
            let pRef = UzuEmbeddingPoolingKernel.referencePool(hidden, mode: mode, attentionMask: mask)
            eval(pGPU, pRef)
            Self.assertFinite(pGPU, label: "pool-\(mode)")
            #expect(Self.maxAbsDiff(pGPU, pRef) < 5e-3)
        }
    }
}

extension UzuMetalOpsVisionKernelsTests {
    @Test("Vision patchify, bilinear 2D position embedding and head padding match reference across merge sizes and dtypes")
    func visionPatchifyPosEmbedAndHeadPadParity() {
        let mean = MLXArray([Float(0.485), 0.456, 0.406])
        let std = MLXArray([Float(0.229), 0.224, 0.225])
        var pixelBytes: [UInt8] = []
        pixelBytes.reserveCapacity(8 * 8 * 3)
        for idx in 0 ..< (8 * 8 * 3) {
            let val = (idx * 13 + 7) % 256
            pixelBytes.append(UInt8(val))
        }
        let pixels = MLXArray(pixelBytes, [8, 8, 3])
        let patchCfg = UzuVisionPatchifyConfig(
            patchSize: 2, mergeSize: 2, temporalPatchSize: 2, outputDType: .bfloat16
        )
        let patchesGPU = UzuVisionMetalKernels.patchify(pixels: pixels, imageMean: mean, imageStd: std, config: patchCfg)
        let patchesRef = UzuVisionMetalKernels.referencePatchify(pixels: pixels, imageMean: mean, imageStd: std, config: patchCfg)
        eval(patchesGPU, patchesRef)
        #expect(patchesGPU.shape == [16, 24])
        #expect(Self.maxAbsDiff(patchesGPU, patchesRef) < 2e-2)

        for (dim, merge) in [(17, 1), (16, 2)] {
            let stream = MLXRandom.normal([16, dim], key: MLXRandom.key(UInt64(147100 + dim))).asType(.bfloat16)
            let table = MLXRandom.normal([36, dim], key: MLXRandom.key(UInt64(147110 + dim))).asType(.bfloat16)
            let posCfg = UzuVisionPosEmbedConfig(side: 6, gridWidth: 4, gridHeight: 4, mergeSize: merge)
            let posGPU = UzuVisionMetalKernels.addPositionEmbedding(stream: stream, table: table, config: posCfg)
            let posRef = UzuVisionMetalKernels.referenceAddPositionEmbedding(stream: stream, table: table, config: posCfg)
            eval(posGPU, posRef)
            #expect(Self.maxAbsDiff(posGPU, posRef) < 2e-2)
        }

        let heads = MLXRandom.normal([4, 3, 7], key: MLXRandom.key(147150)).asType(.float16)
        let paddedUp = UzuVisionMetalKernels.padHeads(heads, inputHeadDim: 7, outputHeadDim: 16)
        let refUp = UzuVisionMetalKernels.referencePadHeads(heads, inputHeadDim: 7, outputHeadDim: 16)
        let slicedDown = UzuVisionMetalKernels.padHeads(paddedUp, inputHeadDim: 16, outputHeadDim: 5)
        let refDown = UzuVisionMetalKernels.referencePadHeads(refUp, inputHeadDim: 16, outputHeadDim: 5)
        eval(paddedUp, refUp, slicedDown, refDown)
        #expect(paddedUp.shape == [4, 3, 16])
        #expect(slicedDown.shape == [4, 3, 5])
        #expect(Self.maxAbsDiff(paddedUp, refUp) == 0)
        #expect(Self.maxAbsDiff(slicedDown, refDown) == 0)
    }

    @Test("TinyModel qwen4 and gemma4Vision shapes achieve exact token/greedy parity and tight float parity")
    func tinyModelQwen4AndGemma4VisionParity() throws {
        let qwen4 = try TinyModel.make(.qwen4)
        qwen4.train(false)
        let cache = try qwen4.newCache(parameters: nil)
        let prompt = MLXArray([Int32(1), 5, 12, 7, 5]).reshaped(1, 5)
        let logits = qwen4(prompt, cache: cache)
        eval(logits)

        let lastLogits = logits[0..., -1, 0...]
        let logCfg = UzuLogitTransformConfig(scale: 1.0 / 0.8, softCap: 30.0)
        let gpuLogits = UzuFusedNormLogitKernel.transformLogits(lastLogits, config: logCfg)
        let refLogits = UzuFusedNormLogitKernel.referenceTransformLogits(lastLogits, config: logCfg)
        let gpuToken = argMax(gpuLogits, axis: -1)
        let refToken = argMax(refLogits, axis: -1)
        eval(gpuLogits, refLogits, gpuToken, refToken)
        #expect(gpuToken.item(Int32.self) == refToken.item(Int32.self))
        #expect(Self.maxAbsDiff(gpuLogits, refLogits) < 1e-4)

        let qkInput = MLXRandom.normal([1, 5, 4, 32], key: MLXRandom.key(147200)).asType(.float32)
        let qkScale = MLXArray.ones([32], dtype: .float32)
        let qkGPU = UzuFusedNormLogitKernel.norm(qkInput, scales: qkScale, config: UzuNormConfig(epsilon: 1e-6))
        let qkRef = MLXFast.rmsNorm(qkInput, weight: qkScale, eps: 1e-6)
        eval(qkGPU.normalized, qkRef)
        #expect(Self.maxAbsDiff(qkGPU.normalized, qkRef) < 1e-5)

        let gemmaVision = try TinyModel.make(.gemma4Vision)
        gemmaVision.train(false)
        let vCache = try gemmaVision.newCache(parameters: nil)
        let vTextLogits = gemmaVision(prompt, cache: vCache)
        let pooled = UzuEmbeddingPoolingKernel.pool(vTextLogits, mode: .mean)
        let refPooled = UzuEmbeddingPoolingKernel.referencePool(vTextLogits, mode: .mean)
        eval(pooled, refPooled)
        #expect(Self.maxAbsDiff(pooled, refPooled) < 1e-5)

        let visionMean = MLXArray([Float(0.5), 0.5, 0.5])
        let visionStd = MLXArray([Float(0.5), 0.5, 0.5])
        let visionPixels = MLXArray((0 ..< (16 * 16 * 3)).map { UInt8(($0 * 19) % 256) }, [16, 16, 3])
        let visionPatches = UzuVisionMetalKernels.patchify(
            pixels: visionPixels, imageMean: visionMean, imageStd: visionStd,
            config: UzuVisionPatchifyConfig(patchSize: 4, mergeSize: 1, temporalPatchSize: 1, outputDType: .float32)
        )
        let visionProj = MLXRandom.normal([16, 16], key: MLXRandom.key(147210)).asType(.float32)
        let visionTable = MLXRandom.normal([64, 16], key: MLXRandom.key(147211)).asType(.float32)
        let posCfg = UzuVisionPosEmbedConfig(side: 8, gridWidth: 4, gridHeight: 4, mergeSize: 1)
        let withPosGPU = UzuVisionMetalKernels.addPositionEmbedding(stream: visionProj, table: visionTable, config: posCfg)
        let withPosRef = UzuVisionMetalKernels.referenceAddPositionEmbedding(stream: visionProj, table: visionTable, config: posCfg)
        let paddedHeadsGPU = UzuVisionMetalKernels.padHeads(
            withPosRef.reshaped(16, 2, 8), inputHeadDim: 8, outputHeadDim: 16
        )
        let paddedHeadsRef = UzuVisionMetalKernels.referencePadHeads(
            withPosRef.reshaped(16, 2, 8), inputHeadDim: 8, outputHeadDim: 16
        )
        eval(visionPatches, withPosGPU, withPosRef, paddedHeadsGPU, paddedHeadsRef)
        #expect(visionPatches.shape == [16, 48])
        #expect(Self.maxAbsDiff(withPosGPU, withPosRef) < 1e-5)
        #expect(Self.maxAbsDiff(paddedHeadsGPU, paddedHeadsRef) == 0)
    }
}
