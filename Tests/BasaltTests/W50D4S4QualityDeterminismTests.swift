import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W50D4S4QualityDeterminismTests", .serialized)
struct W50D4S4QualityDeterminismTests {
    @Test("Regularized Hessian-LDLQ prevents nullspace collapse and improves held-out loss on rank-deficient activations")
    func regularizedRankDeficientHessianPreventsNullspaceCollapse() throws {
        let (rows, cols) = (48, 256)
        let (wMLX, hCal, hVal) = makeRankDeficientFixture(rows: rows, cols: cols, activeRank: 16)
        let seedKey = "w50.layer0.self_attn.o_proj"

        let regularized = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: hCal, seedKey: seedKey, sampleCount: 16)
        var overfitConfig = D4S4HessianConfig()
        overfitConfig.damp = 0.01
        overfitConfig.flipSweeps = 2
        let overfit = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: hCal, seedKey: seedKey, config: overfitConfig, sampleCount: nil)

        let regW = regularized.storage.values(dtype: .float32)
        let overfitW = overfit.storage.values(dtype: .float32)
        eval(regW, overfitW)
        let refFlat = wMLX.asArray(Float.self)
        let regFlat = regW.asArray(Float.self)
        let overfitFlat = overfitW.asArray(Float.self)

        #expect(regFlat.allSatisfy { $0.isFinite })
        let regCos = Self.cosineSimilarity(refFlat, regFlat)
        let overfitCos = Self.cosineSimilarity(refFlat, overfitFlat)
        #expect(regCos > 0.92)
        #expect(regCos > overfitCos)
        #expect(Self.normRatio(refFlat, regFlat) <= 1.03)

        let regValLoss = MACaQMath.hessianLoss(values: regW, target: wMLX, hessian: hVal)
        let overfitValLoss = MACaQMath.hessianLoss(values: overfitW, target: wMLX, hessian: hVal)
        #expect(regValLoss.isFinite && overfitValLoss.isFinite)
        #expect(regValLoss < overfitValLoss)

        #expect(D4S4HessianEncoder.effectiveDamp(baseDamp: 0.15, cols: 9216, sampleCount: 4096) > 0.25)
        #expect(D4S4HessianEncoder.effectiveDamp(baseDamp: 0.15, cols: 1024, sampleCount: 4096) == 0.15)
        #expect(D4S4HessianEncoder.effectiveDamp(baseDamp: 0.80, cols: 1024, sampleCount: 64) == 0.80)

        let repeatedBatches = Array(repeating: Array(repeating: Int32(7), count: 256), count: 8)
        #expect(D4S4HessianEncoder.effectiveCalibrationSamples(batches: repeatedBatches) == 2)
        let diverseBatches = (0 ..< 4).map { b in (0 ..< 64).map { Int32(b * 64 + $0 + 1) } }
        #expect(D4S4HessianEncoder.effectiveCalibrationSamples(batches: diverseBatches) == 256)
    }

    @Test("Heavy-tailed outlier weights and channel spikes preserve cosine > 0.90 across weight-only and Hessian paths")
    func heavyTailedOutlierMatricesExceedPointNineZeroCosine() throws {
        let (rows, cols) = (64, 256)
        let (wRaw, wMLX, xMLX, hMLX, biasMLX) = makeHeavyTailedOutlierFixture(rows: rows, cols: cols)

        let weightOnlyPayload = try D4S4MathCore.quantizeRows(wRaw, rows: rows, columns: cols)
        let weightOnlyDecoded = try D4S4MathCore.dequantizeRows(weightOnlyPayload)
        #expect(weightOnlyDecoded.allSatisfy { $0.isFinite })
        #expect(Self.cosineSimilarity(wRaw, weightOnlyDecoded) > 0.90)

        let hessianEncoded = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: hMLX, seedKey: "w50.outlier.down_proj", sampleCount: 256)
        let hessianW = hessianEncoded.storage.values(dtype: .float32)
        let layer = D4S4Linear(hessianEncoded.storage, bias: biasMLX)
        let yActual = layer(xMLX)
        let yRef = matmul(xMLX.asType(.float32), wMLX.T) + biasMLX.asType(.float32)
        eval(hessianW, yActual, yRef)

        let hessianFlat = hessianW.asArray(Float.self)
        #expect(hessianFlat.allSatisfy { $0.isFinite })
        #expect(Self.cosineSimilarity(wRaw, hessianFlat) > 0.90)
        #expect(Self.cosineSimilarity(yRef.flattened().asArray(Float.self), yActual.asType(.float32).flattened().asArray(Float.self)) > 0.95)
    }

    @Test("Ladder coordinate refinement monotonically improves regularized Hessian loss with valid nibbles")
    func ladderRefinementMonotonicallyImprovesRegularizedLoss() throws {
        let (rows, cols) = (32, 256)
        let (wMLX, hCal, _) = makeRankDeficientFixture(rows: rows, cols: cols, activeRank: 32)
        let seedKey = "w50.ladder.refine"
        let signs = D4S4MathCore.hadamardSigns(columns: cols, seedKey: seedKey)
        let factors = MLXArray(signs, [cols]).asType(.bfloat16)
        let wRot = FusedKroneckerRHT.blockHadamardForward(
            wMLX, signs: factors, blockSize: D4S4Constants.hadamardBlockSize)
        let h1 = FusedKroneckerRHT.blockHadamardForward(
            hCal, signs: factors, blockSize: D4S4Constants.hadamardBlockSize)
        let hRot = FusedKroneckerRHT.blockHadamardForward(
            h1.T, signs: factors, blockSize: D4S4Constants.hadamardBlockSize).T
        let hReg = D4S4HessianEncoder.regularizeHessian(Float(0.5) * (hRot + hRot.T), cols: cols, damp: 0.15)
        let encoded = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: hCal, seedKey: seedKey, sampleCount: 256)
        let perturbedIndices = MLXArray(
            [UInt8](repeating: 0x00, count: rows * (cols / D4S4Constants.columnsPerLadderIndexByte)),
            [rows, cols / D4S4Constants.columnsPerLadderIndexByte])
        let perturbed = D4S4HessianEncoder.QuantCandidate(
            codes: encoded.codes, rowScales: encoded.rowScales, ladderIndices: perturbedIndices)
        let tableF = encoded.table.asType(.float32)
        let ladderF = encoded.ladder.asType(.float32)
        let beforeDeq = D4S4HessianEncoder.dequantizeRotated(
            codes: perturbed.codes, rowScales: perturbed.rowScales,
            ladderIndices: perturbed.ladderIndices, ladderF: ladderF, tableF: tableF)
        let refined = D4S4HessianEncoder.refineLadderIndices(
            candidate: perturbed, wRot: wRot, hRot: hReg, tableF: tableF, ladderF: ladderF)
        let afterDeq = D4S4HessianEncoder.dequantizeRotated(
            codes: refined.codes, rowScales: refined.rowScales,
            ladderIndices: refined.ladderIndices, ladderF: ladderF, tableF: tableF)
        let lossBefore = MACaQMath.hessianLoss(values: beforeDeq, target: wRot, hessian: hReg)
        let lossAfter = MACaQMath.hessianLoss(values: afterDeq, target: wRot, hessian: hReg)
        #expect(lossBefore.isFinite && lossAfter.isFinite)
        #expect(lossAfter < lossBefore)
        #expect(refined.ladderIndices.shape == [rows, cols / D4S4Constants.columnsPerLadderIndexByte])
        #expect(refined.ladderIndices.dtype == .uint8)
    }
}

extension W50D4S4QualityDeterminismTests {
    @Test("Repeated quantization produces bit-exact bytes across EM, flip, row-block, and full directory conversion")
    func bitExactReproducibilityAcrossRepeatedEncodesAndDirectoryRuns() async throws {
        let (rows, cols) = (32, 256)
        let (wRaw, wMLX, _, hMLX, _) = makeHeavyTailedOutlierFixture(rows: rows, cols: cols)
        let serialPayload = try D4S4MathCore.quantizeRows(wRaw, rows: rows, columns: cols)
        let blockedPayload = try await D4S4MathCore.quantizeRowBlocks(wRaw, rows: rows, columns: cols)
        #expect(serialPayload == blockedPayload)

        for (emSteps, flipSweeps) in [(0, 0), (1, 0), (1, 1)] {
            var config = D4S4HessianConfig()
            config.emSteps = emSteps
            config.flipSweeps = flipSweeps
            let first = try D4S4HessianEncoder.quantizeProjection(
                weight: wMLX, hessian: hMLX, seedKey: "w50.repeat.\(emSteps).\(flipSweeps)",
                config: config, sampleCount: 256)
            let second = try D4S4HessianEncoder.quantizeProjection(
                weight: wMLX, hessian: hMLX, seedKey: "w50.repeat.\(emSteps).\(flipSweeps)",
                config: config, sampleCount: 256)
            let bytesA = first.serialized(base: "p").mapValues { $0.asData(access: .copy).data }
            let bytesB = second.serialized(base: "p").mapValues { $0.asData(access: .copy).data }
            #expect(bytesA == bytesB)
        }

        let root = try BlockFP8TestFixtures.makeTempDirectory("w50-d4s4-repro")
        defer { try? FileManager.default.removeItem(at: root) }
        let denseDir = try exportDenseTinyQwen3Small(under: root)
        let outA = root.appending(component: "d4-a")
        let outB = root.appending(component: "d4-b")
        let reqA = ModelConversionRequest(source: denseDir.path, outputId: "local/w50-d4-a", target: .d4s4)
        let reqB = ModelConversionRequest(source: denseDir.path, outputId: "local/w50-d4-b", target: .d4s4)
        _ = try await UzuD4S4Converter.convertDirectory(request: reqA, sourceURL: denseDir, outputURL: outA, onProgress: { _ in })
        _ = try await UzuD4S4Converter.convertDirectory(request: reqB, sourceURL: denseDir, outputURL: outB, onProgress: { _ in })

        let shardA = try #require(try SafetensorsIndexResolver.resolve(in: outA).shardURLs.first)
        let shardB = try #require(try SafetensorsIndexResolver.resolve(in: outB).shardURLs.first)
        let (arraysA, metaA) = try loadArraysAndMetadata(url: shardA)
        let (arraysB, metaB) = try loadArraysAndMetadata(url: shardB)
        #expect(metaA == metaB)
        #expect(Set(arraysA.keys) == Set(arraysB.keys))
        for key in arraysA.keys.sorted() {
            let ta = try #require(arraysA[key])
            let tb = try #require(arraysB[key])
            #expect(ta.shape == tb.shape && ta.dtype == tb.dtype)
            #expect(ta.asData(access: .copy).data == tb.asData(access: .copy).data)
        }
    }

    @Test("CPU dequantization, Uzu reader, and Metal qmv/prefill kernels match across dtypes and bias modes (DJ-1)")
    func cpuAndMetalProjectionParityAcrossDTypesAndBatchSizes() throws {
        let (rows, cols) = (32, 256)
        let (_, wMLX, _, hMLX, biasF32) = makeHeavyTailedOutlierFixture(rows: rows, cols: cols)
        let encoded = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: hMLX, seedKey: "w50.parity.proj", sampleCount: 256)
        let denseStorage = encoded.storage.values(dtype: .float32)
        var consumed: Set<String> = []
        let denseReader = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: .d4s4(layout: .outputInput), prefix: "proj", dtype: .float32),
            arrays: encoded.serialized(base: "proj"), consumed: &consumed)
        let payload = D4S4Payload(
            codes: encoded.codes.asArray(UInt8.self),
            rowScales: encoded.rowScales.asArray(Float.self),
            ladderIndices: encoded.ladderIndices.asArray(UInt8.self),
            ladder: encoded.ladder.asType(.float32).asArray(Float.self),
            table: encoded.table.asArray(Int8.self),
            shape: D4S4Shape(rows: rows, columns: cols))
        let cpuRot = MLXArray(try D4S4MathCore.dequantizeRows(payload), [rows, cols])
        let denseCPU = FusedKroneckerRHT.blockHadamardInverse(
            cpuRot, signs: encoded.hadamardFactors, blockSize: D4S4Constants.hadamardBlockSize)
        eval(denseStorage, denseReader, denseCPU)
        #expect(consumed.count == 6)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(denseStorage, denseReader) < 1e-4)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(denseStorage, denseCPU) < 1e-4)

        let registry = NativeKernelStatusRegistry()
        try D4S4Metal.$registry.withValue(registry) {
            for dtype in [DType.float32, .float16, .bfloat16] {
                let tol: Float = dtype == .float32 ? 3e-4 : (dtype == .float16 ? 5e-3 : 1.5e-2)
                for hasBias in [false, true] {
                    let bias: MLXArray? = hasBias ? biasF32.asType(dtype) : nil
                    let layer = D4S4Linear(encoded.storage, bias: bias)
                    for batch in [1, 3, 7] {
                        let x = MLXArray(
                            (0 ..< batch * cols).map { Float((($0 * 17 + 9) % 31) - 15) / 16.0 },
                            [1, batch, cols]
                        ).asType(dtype)
                        let actual = layer(x)
                        var ref = matmul(x.asType(.float32), denseStorage.T)
                        if let bias { ref = ref + bias.asType(.float32) }
                        eval(actual, ref)
                        let scale = max(Float(1.0), abs(ref).max().item(Float.self))
                        let diff = try BlockFP8TestFixtures.maxAbsDiff(actual, ref)
                        #expect(diff <= tol * scale)
                    }
                }
            }
        }
        if Device.defaultDevice() == .gpu {
            let kernels = registry.snapshot().kernels
            #expect(kernels.contains { $0.name == "basalt_d4s4_qmv" && $0.hitCount > 0 })
            #expect(kernels.contains { $0.name == "basalt_d4s4_prefill" && $0.hitCount > 0 })
            #expect(kernels.allSatisfy { $0.fallbackCount == 0 })
        }
    }

    @Test("Default D4S4 calibration corpus is diverse, high-rank, and disjoint from probe and primality prompts")
    func defaultCalibrationCorpusIsDiverseAndLeakFree() {
        let corpus = D4S4HessianEncoder.defaultCalibrationCorpus
        let words = corpus.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber })
        let uniqueWords = Set(words)
        #expect(corpus.utf8.count > 12_000)
        #expect(uniqueWords.count > 600)
        #expect(D4S4HessianEncoder.defaultCalibrationChatTurns.count == 16)
        #expect(!corpus.localizedCaseInsensitiveContains("is_prime"))
        #expect(!corpus.contains(String(ModelProbe.perplexityText.prefix(48))))
        let defaults = D4S4HessianConfig()
        #expect(defaults.calibrationBatches == 16)
        #expect(defaults.damp == 0.15)
        #expect(defaults.flipSweeps == 0)
    }
}

private extension W50D4S4QualityDeterminismTests {
    func exportDenseTinyQwen3Small(under root: URL) throws -> URL {
        let denseDir = root.appending(component: "dense")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        let teacher = try TinyModel.make(.qwen3Small)
        var config = try #require(
            try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any])
        config["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: config).write(to: denseDir.appending(component: "config.json"))
        let flat = Dictionary(uniqueKeysWithValues: teacher.parameters().flattened())
        try save(arrays: flat, metadata: ["format": "mlx"], url: denseDir.appending(component: "model.safetensors"))
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: denseDir)
        return denseDir
    }

    func makeRankDeficientFixture(
        rows: Int, cols: Int, activeRank: Int
    ) -> (weight: MLXArray, hCal: MLXArray, hVal: MLXArray) {
        var rng = SplitMix64(seed: 0x50D4_5418_0307)
        func nextSigned() -> Float {
            Float(Double(rng.next() & 0xFFFF) / 32768.0 - 1.0)
        }
        var wRaw = [Float](repeating: 0, count: rows * cols)
        for i in 0 ..< wRaw.count { wRaw[i] = nextSigned() * 0.12 }
        var xCal = [Float](repeating: 0, count: activeRank * cols)
        for i in 0 ..< xCal.count { xCal[i] = nextSigned() * 0.7 }
        var xVal = [Float](repeating: 0, count: cols * cols)
        for i in 0 ..< xVal.count { xVal[i] = nextSigned() * 0.4 }
        let calM = MLXArray(xCal, [activeRank, cols])
        let valM = MLXArray(xVal, [cols, cols])
        let hCal = matmul(calM.T, calM) * (Float(1.0) / Float(activeRank))
        let hVal = matmul(valM.T, valM) * (Float(1.0) / Float(cols))
        let wMLX = MLXArray(wRaw, [rows, cols])
        eval(wMLX, hCal, hVal)
        return (wMLX, hCal, hVal)
    }

    func makeHeavyTailedOutlierFixture(
        rows: Int, cols: Int
    ) -> (raw: [Float], weight: MLXArray, input: MLXArray, hessian: MLXArray, bias: MLXArray) {
        var rng = SplitMix64(seed: 0x50D4_0071_1E03)
        func nextSigned() -> Float {
            Float(Double(rng.next() & 0xFFFF) / 32768.0 - 1.0)
        }
        var wRaw = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                wRaw[r * cols + c] = nextSigned() * 0.10
            }
            wRaw[r * cols + (r * 13) % cols] = r.isMultiple(of: 2) ? 2.8 : -2.6
            wRaw[r * cols + (r * 29 + 7) % cols] = r.isMultiple(of: 2) ? -2.1 : 2.3
        }
        let samples = 256
        var xRaw = [Float](repeating: 0, count: samples * cols)
        for s in 0 ..< samples {
            for c in 0 ..< cols {
                let amp: Float = (c == 5 || c == 67 || c == 193) ? 8.0 : 0.6
                xRaw[s * cols + c] = nextSigned() * amp
            }
        }
        let xMLX = MLXArray(xRaw, [samples, cols])
        let hMLX = matmul(xMLX.T, xMLX) * (Float(1.0) / Float(samples))
        let bias = MLXArray((0 ..< rows).map { Float(($0 % 11) - 5) * 0.1 }, [rows])
        let wMLX = MLXArray(wRaw, [rows, cols])
        eval(wMLX, xMLX, hMLX, bias)
        return (wRaw, wMLX, xMLX, hMLX, bias)
    }

    static func cosineSimilarity(_ lhs: [Float], _ rhs: [Float]) -> Double {
        guard !lhs.isEmpty, lhs.count == rhs.count else { return 0 }
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for i in 0 ..< lhs.count {
            let a = Double(lhs[i])
            let b = Double(rhs[i])
            dot += a * b
            normA += a * a
            normB += b * b
        }
        let denom = (normA * normB).squareRoot()
        return denom > 0 ? dot / denom : 0
    }

    static func normRatio(_ reference: [Float], _ actual: [Float]) -> Double {
        let refSq = reference.reduce(0.0) { $0 + Double($1) * Double($1) }
        let actSq = actual.reduce(0.0) { $0 + Double($1) * Double($1) }
        return refSq > 0 ? (actSq / refSq).squareRoot() : .infinity
    }
}
