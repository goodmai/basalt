import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W40 fast QTIP block-diagonal Hessian, batched LDLQ, and bounded encoder parity (#1779)", .serialized)
struct W40FastQTIPConverterTests {
    @Test("blockDiagonalColumns and effectiveMaxTilesPerLaunch choose aligned blocks and bound backpointer VRAM")
    func blockSizingAndMemoryCap() throws {
        for small in [64, 128, 256, 512] {
            #expect(QTIPQuantizer.blockDiagonalColumns(for: small) == nil)
        }
        for dim in [768, 1024, 1536, 2048, 2112, 2560, 2816, 3072, 4096, 5120, 9216, 9728, 12288, 17408] {
            let blockCols = try #require(QTIPQuantizer.blockDiagonalColumns(for: dim))
            #expect(blockCols >= 64 && blockCols <= QTIPQuantizer.defaultBlockColumns)
            #expect(blockCols.isMultiple(of: 16))
            #expect(dim.isMultiple(of: blockCols))
        }
        for rate in QTIPRate.allCases {
            let cap = QTIPMetal.effectiveMaxTilesPerLaunch(rate: rate)
            #expect(cap >= 1)
            #expect(cap * 128 * rate.numStates <= QTIPMetal.maxBackpointerBytes)
            #expect(QTIPMetal.effectiveMaxTilesPerLaunch(rate: rate, requested: 12) == 12)
        }
    }

    @Test("Small matrices (N <= 512) preserve exact 2D upperCholesky and bit-identical encodeBlockLDLQ parity",
          arguments: QTIPRate.allCases)
    func smallMatrixExactParity(rate: QTIPRate) throws {
        let (m, n, samples) = (64, 512, 256)
        let (w, xRaw) = Self.correlatedProblem(rows: m, cols: n, samples: samples, seed: 4001 + UInt64(rate.rawValue))
        let rhtIn = try #require(KroneckerRHT(dimension: n, seed: 101))
        let rhtOut = try #require(KroneckerRHT(dimension: m, seed: 202))
        let tlut = MLXArray(QTIPCodebook.baseLUTValues(rate: rate), [512, 2]).asType(.float16)
        eval(tlut)

        let hRot = try #require(QTIPQuantizer.rotatedHessian(samples: [xRaw], rhtIn: rhtIn))
        let chol = QTIPQuantizer.upperCholesky(hRot, damping: 0.01)
        #expect(chol.u.shape == [n, n])
        #expect(chol.diagInv.shape == [n / 16, 16, 16])

        let lowerMax = abs(tril(chol.u, k: -1)).max()
        let damp = maximum(Float(1e-6), Float(0.01) * diagonal(hRot).mean())
        let expectedDamped = hRot + eye(n, dtype: .float32) * damp
        let reconDiff = Self.reconstructionError(chol.u, expected: expectedDamped)
        eval(lowerMax)
        #expect(lowerMax.item(Float.self) == 0)
        #expect(reconDiff < 1e-3)

        let (wNorm, _) = QTIPQuantizer.prepareNormalizedWeight(weight: w, rhtIn: rhtIn, rhtOut: rhtOut)
        let pStrip = QTIPQuantizer.encodeBlockLDLQ(wNorm: wNorm, factors: chol, tlut: tlut, rate: rate, panelStrips: 1)
        let pPanel = QTIPQuantizer.encodeBlockLDLQ(wNorm: wNorm, factors: chol, tlut: tlut, rate: rate, panelStrips: 16)
        eval(pStrip, pPanel)
        #expect(pStrip.asArray(UInt32.self) == pPanel.asArray(UInt32.self))
    }

    @Test("Block-diagonal Hessian and batched LDLQ match per-block exact LDLQ bit-identically at N = 1024",
          arguments: QTIPRate.allCases)
    func blockDiagonalMatchesPerBlockExactBitIdentically(rate: QTIPRate) throws {
        let (m, n, samples) = (64, 1024, 256)
        let blockCols = try #require(QTIPQuantizer.blockDiagonalColumns(for: n))
        let numBlocks = n / blockCols
        let stripsPerBlock = blockCols / 16
        let (w, xRaw) = Self.correlatedProblem(rows: m, cols: n, samples: samples, seed: 4100 + UInt64(rate.rawValue))
        let rhtIn = try #require(KroneckerRHT(dimension: n, seed: 303))
        let rhtOut = try #require(KroneckerRHT(dimension: m, seed: 404))
        let tlut = MLXArray(QTIPCodebook.baseLUTValues(rate: rate), [512, 2]).asType(.float16)
        eval(tlut)

        let fullH = try #require(QTIPQuantizer.rotatedHessian(samples: [xRaw], rhtIn: rhtIn))
        let blockH = try #require(QTIPQuantizer.rotatedBlockHessian(samples: [xRaw], rhtIn: rhtIn, blockCols: blockCols))
        let extractedH = QTIPQuantizer.extractDiagonalBlocks(fullH, blockCols: blockCols)
        let hDiff = abs(blockH - extractedH).max()
        eval(hDiff)
        #expect(blockH.shape == [numBlocks, blockCols, blockCols])
        #expect(hDiff.item(Float.self) < 1e-4)

        let cholFromBlocks = QTIPQuantizer.upperCholeskyBlocks(blockH, damping: 0.01)
        let cholFromFull = QTIPQuantizer.upperCholesky(fullH, damping: 0.01)
        #expect(cholFromBlocks.u.shape == [numBlocks, blockCols, blockCols])
        #expect(cholFromFull.u.shape == [numBlocks, blockCols, blockCols])
        #expect(cholFromBlocks.diagInv.shape == [n / 16, 16, 16])

        let lowerMax = abs(tril(cholFromBlocks.u, k: -1)).max()
        let uDiff = abs(cholFromBlocks.u - cholFromFull.u).max()
        let damp = maximum(Float(1e-6), Float(0.01) * diagonal(blockH, axis1: 1, axis2: 2).mean())
        let expectedDamped = blockH + eye(blockCols, dtype: .float32).reshaped(1, blockCols, blockCols) * damp
        let reconDiff = Self.reconstructionError(cholFromBlocks.u, expected: expectedDamped)
        eval(lowerMax, uDiff)
        #expect(lowerMax.item(Float.self) == 0)
        #expect(uDiff.item(Float.self) < 1e-4)
        #expect(reconDiff < 1e-3)

        let (wNorm, _) = QTIPQuantizer.prepareNormalizedWeight(weight: w, rhtIn: rhtIn, rhtOut: rhtOut)
        let batchedPacked = QTIPQuantizer.encodeBlockLDLQ(
            wNorm: wNorm, factors: cholFromBlocks, tlut: tlut, rate: rate)
        let multiBatchPacked = QTIPQuantizer.encodeBlockLDLQBatched(
            wNorm: wNorm, factors: cholFromBlocks, tlut: tlut, rate: rate, maxBatchFloats: 1)
        var manualBlocks: [MLXArray] = []
        for bIdx in 0 ..< numBlocks {
            let (c0, c1) = (bIdx * blockCols, (bIdx + 1) * blockCols)
            let (s0, s1) = (bIdx * stripsPerBlock, (bIdx + 1) * stripsPerBlock)
            let subFactors = (u: cholFromBlocks.u[bIdx], diagInv: cholFromBlocks.diagInv[s0 ..< s1])
            manualBlocks.append(QTIPQuantizer.encodeBlockLDLQ(
                wNorm: wNorm[0..., c0 ..< c1], factors: subFactors, tlut: tlut, rate: rate, panelStrips: 16))
        }
        let manualPacked = concatenated(manualBlocks, axis: 1)
        eval(batchedPacked, multiBatchPacked, manualPacked)
        let manualWords = manualPacked.asArray(UInt32.self)
        #expect(batchedPacked.asArray(UInt32.self) == manualWords)
        #expect(multiBatchPacked.asArray(UInt32.self) == manualWords)
    }

    @Test("Large matrices (N = 2048 and 4096, M = 256) with block-diagonal LDLQ beat RTN with valid wire format",
          arguments: [2048, 4096])
    func largeMatrixBlockDiagonalLDLQBeatsRTN(n: Int) throws {
        let (m, samples) = (256, 256)
        let rate = QTIPRate.threeBPW
        let blockCols = try #require(QTIPQuantizer.blockDiagonalColumns(for: n))
        let (w, xRaw) = Self.correlatedProblem(rows: m, cols: n, samples: samples, seed: 4200 + UInt64(n))
        let yRef = matmul(xRaw, w.T)
        eval(yRef)

        let rhtIn = try #require(KroneckerRHT(dimension: n, seed: 505))
        let rhtOut = try #require(KroneckerRHT(dimension: m, seed: 606))
        let spec = QTIPLayerSpec(rate: rate, rhtIn: rhtIn, rhtOut: rhtOut)
        let tlut = MLXArray(QTIPCodebook.baseLUTValues(rate: rate), [512, 2]).asType(.float16)
        eval(tlut)

        let hBlocks = try #require(QTIPQuantizer.rotatedBlockHessian(samples: [xRaw], rhtIn: rhtIn, blockCols: blockCols))
        let chol = QTIPQuantizer.upperCholeskyBlocks(hBlocks, damping: 0.01)
        #expect(chol.u.shape == [n / blockCols, blockCols, blockCols])
        #expect(chol.diagInv.shape == [n / 16, 16, 16])

        let qRTN = QTIPQuantizer.quantizeMatrix(weight: w, bias: nil, spec: spec, choleskyFactors: nil, tlut: tlut)
        let qLDLQ = QTIPQuantizer.quantizeMatrix(weight: w, bias: nil, spec: spec, choleskyFactors: chol, tlut: tlut)
        #expect(qLDLQ.shape == (m, n))
        #expect(qLDLQ.weight.shape == [m / 16, (n / 16) * rate.wordsPerTile])
        #expect(qLDLQ.weight.dtype == .uint32)
        #expect(qLDLQ.rowScales.shape == [m / 16])
        #expect(qLDLQ.tlut.shape == [512, 2])

        let wDecLDLQ = qLDLQ.decodedWeight(dtype: .float32)
        let wDecRTN = qRTN.decodedWeight(dtype: .float32)
        let yFwd = qLDLQ(xRaw[0 ..< 4])
        let yExplicit = matmul(xRaw[0 ..< 4], wDecLDLQ.T)
        let fwdRelErr = abs(yFwd - yExplicit).max() / maximum(Float(1e-5), abs(yExplicit).max())
        let errRTN = ((matmul(xRaw, wDecRTN.T) - yRef).square()).mean()
        let errLDLQ = ((matmul(xRaw, wDecLDLQ.T) - yRef).square()).mean()
        let finiteW = all(isFinite(wDecLDLQ))
        let finiteY = all(isFinite(yFwd))
        eval(fwdRelErr, errRTN, errLDLQ, finiteW, finiteY)

        #expect(finiteW.item(Bool.self))
        #expect(finiteY.item(Bool.self))
        #expect(fwdRelErr.item(Float.self) < 1e-3)
        #expect(errLDLQ.item(Float.self) < errRTN.item(Float.self) * 0.90)
    }
}

extension W40FastQTIPConverterTests {
    @Test("QTIP residual detects factor error hidden by a float32 product")
    func reconstructionErrorRetainsLowBits() {
        let factor = MLXArray([Float(512.125)], [1, 1])
        let target = MLXArray([Float(262272)], [1, 1])
        #expect(Self.reconstructionError(factor, expected: target) == 0.015625)
    }

    private static func reconstructionError(_ u: MLXArray, expected: MLXArray) -> Double {
        eval(u, expected)
        let factor = u.asType(.float64, stream: .cpu)
        let transposed = factor.swappedAxes(-1, -2, stream: .cpu)
        let product = matmul(factor, transposed, stream: .cpu)
        let diff = subtract(product, expected.asType(.float64, stream: .cpu), stream: .cpu)
        return abs(diff, stream: .cpu).max(stream: .cpu).item(Double.self)
    }

    private static func correlatedProblem(
        rows m: Int, cols n: Int, samples: Int, seed: UInt64
    ) -> (w: MLXArray, xRaw: MLXArray) {
        let (w, xRaw) = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let wBase = MLXRandom.normal([m, n])
            let latent = MLXRandom.normal([samples, 16])
            let mixer = MLXRandom.normal([16, n])
            let noise = MLXRandom.normal([samples, n]) * Float(0.08)
            let scales = exp(MLXArray((0 ..< n).map { Float(Double($0) / Double(n) * 2.5) })).reshaped(1, n)
            return (wBase, (matmul(latent, mixer) + noise) * scales)
        }
        eval(w, xRaw)
        return (w, xRaw)
    }

    @Test("Optimized QTIPMetal.encodeTiles matches CPU QTIPReference on odd tile counts across all rates",
          arguments: QTIPRate.allCases)
    func optimizedMetalEncoderMatchesCPUReference(rate: QTIPRate) {
        let tlut = MLXArray(QTIPCodebook.baseLUTValues(rate: rate), [512, 2]).asType(.float16)
        eval(tlut)
        let tlutHost = tlut.asType(.float32).asArray(Float.self)
        let edgeCodes = QTIPCodebook.edgeCodeTableValues()

        for count in [1, 3, 7] {
            let tiles = MLXRandom.normal([count, 256], key: MLXRandom.key(UInt64(8000 + rate.rawValue * 17 + count)))
            eval(tiles)
            let host = tiles.asArray(Float.self)
            let (gpuP, gpuH) = QTIPMetal.encodeTiles(tiles, tlut: tlut, rate: rate)
            eval(gpuP, gpuH)
            let gpuWords = gpuP.asArray(UInt32.self)
            let gpuDecoded = gpuH.asArray(Float.self)
            #expect(gpuWords.count == count * rate.wordsPerTile)
            #expect(gpuDecoded.count == count * 256)

            var (cpuMSE, gpuMSE) = (0.0, 0.0)
            for t in 0 ..< count {
                let slice = Array(host[(t * 256) ..< ((t + 1) * 256)])
                let (_, cpuDec) = QTIPReference.encodeTile(
                    tile: slice, tlut: tlutHost, edgeCodes: edgeCodes, rate: rate)
                let tileWords = Array(gpuWords[(t * rate.wordsPerTile) ..< ((t + 1) * rate.wordsPerTile)])
                let decodedFromWords = QTIPReference.decodeTile(words: tileWords, tlut: tlutHost, rate: rate)
                let gpuSlice = Array(gpuDecoded[(t * 256) ..< ((t + 1) * 256)])
                #expect((zip(decodedFromWords, gpuSlice).map { abs($0 - $1) }.max() ?? 1) < 1e-6)
                cpuMSE += zip(slice, cpuDec).reduce(0.0) { $0 + Double(($1.0 - $1.1) * ($1.0 - $1.1)) }
                gpuMSE += zip(slice, gpuSlice).reduce(0.0) { $0 + Double(($1.0 - $1.1) * ($1.0 - $1.1)) }
            }
            #expect(abs(gpuMSE - cpuMSE) / max(1e-9, cpuMSE) < 1e-4)
        }
    }

    @Test("TinyModel.make(.qwen35) QTIP 3.0 bpw quantization preserves #228 greedy token and logit parity")
    func tinyQwen35ThreeBPWParity() throws {
        let model = try TinyModel.make(.qwen35)
        let calibBatches: [[Int32]] = [
            (0 ..< 24).map { Int32(($0 * 7 + 3) % 200) },
            (0 ..< 24).map { Int32(($0 * 13 + 11) % 200) }
        ]
        var cfg = QTIPConfig(rate: .threeBPW)
        cfg.minDimension = 16
        cfg.blockGroupSize = 2
        let summary = try QTIPQuantizer.quantizeModel(model, calibrationTokenBatches: calibBatches, config: cfg)
        #expect(summary.quantizedLayers > 0 && summary.quantizedWeights > 0)

        let prompt = MLXArray([Int32(5), Int32(19), Int32(42), Int32(88), Int32(120)])[.newAxis]
        let qtipLogits = model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits[0].asType(.float32)
        eval(qtipLogits)

        let root = model as Module
        let embedDType = root.parameters().flattened()
            .first(where: { $0.1.dtype.isFloatingPoint && $0.0.contains("embed") })?.1.dtype ?? .float32
        for (path, mod) in root.namedModules() {
            guard let qLayer = mod as? QTIPLinear else { continue }
            let explicit = Linear(weight: qLayer.decodedWeight(dtype: embedDType), bias: qLayer.bias)
            eval(explicit)
            try PVTuner.swapModule(path, with: explicit, in: root)
        }
        MLXInferenceEngine.settle(root)
        let denseLogits = model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits[0].asType(.float32)
        let maxDiff = abs(qtipLogits - denseLogits).max()
        let qGreedy = argMax(qtipLogits, axis: -1)
        let dGreedy = argMax(denseLogits, axis: -1)
        eval(maxDiff, qGreedy, dGreedy)
        #expect(maxDiff.item(Float.self) < 5e-2)
        #expect(qGreedy.asArray(Int32.self) == dGreedy.asArray(Int32.self))
    }
}
