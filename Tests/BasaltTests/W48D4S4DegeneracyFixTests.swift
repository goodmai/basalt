import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W48D4S4DegeneracyFixTests", .serialized)
struct W48D4S4DegeneracyFixTests {
    @Test("D4S4 Hessian-LDLQ encode -> pack -> unpack -> dequantize achieves cosine > 0.98, beats blind RTN, and preserves bias (DJ-1)")
    func encodePackUnpackDequantParityAndBiasPreservation() throws {
        let (rows, cols) = (32, 256)
        let (wMLX, xMLX, hMLX, biasMLX) = makeCorrelatedProjectionFixture(rows: rows, cols: cols)
        let seedKey = "w48.layer0.mlp.down_proj"
        let calibrated = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: hMLX, seedKey: seedKey)
        let blindRTN = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: nil, seedKey: seedKey)

        let storageDeq = try assertThreeWayDequantParity(calibrated, rows: rows, cols: cols)
        let layer = D4S4Linear(calibrated.storage, bias: biasMLX)
        let yActual = layer(xMLX)
        let yDense = matmul(xMLX.asType(.float32), storageDeq.T) + biasMLX.asType(.float32)
        let yRef = matmul(xMLX.asType(.float32), wMLX.T) + biasMLX.asType(.float32)
        eval(yActual, yDense, yRef)
        let actualFlat = yActual.asType(.float32).flattened().asArray(Float.self)
        let refFlat = yRef.flattened().asArray(Float.self)
        #expect(actualFlat.allSatisfy { $0.isFinite })
        #expect(try BlockFP8TestFixtures.maxAbsDiff(yActual, yDense) < 2e-3)
        #expect(Self.cosineSimilarity(refFlat, actualFlat) > 0.98)
        #expect(Self.normalizedMSE(refFlat, actualFlat) < 0.04)

        let rtnDeq = blindRTN.storage.values(dtype: .float32)
        let ldlqHLoss = MACaQMath.hessianLoss(values: storageDeq, target: wMLX, hessian: hMLX)
        let rtnHLoss = MACaQMath.hessianLoss(values: rtnDeq, target: wMLX, hessian: hMLX)
        #expect(ldlqHLoss.isFinite && rtnHLoss.isFinite)
        #expect(ldlqHLoss < 0.5 * rtnHLoss)

        let nanW = MLXArray([Float](repeating: .nan, count: rows * cols), [rows, cols])
        #expect(throws: BasaltError.self) {
            _ = try D4S4HessianEncoder.quantizeProjection(weight: nanW, hessian: hMLX, seedKey: "bad")
        }
    }

    @Test("D4S4 calibrated Int8 codebook and adaptive ladder achieve direct round-trip cosine > 0.98 on structured weights")
    func structuredMatrixRoundTripHighCosine() throws {
        let (rows, cols) = (64, 256)
        let seedKey = "w48.structured"
        var rotRaw = [Float](repeating: 0, count: rows * cols)
        let palette: [[Float]] = [
            [0.8, -0.4, 0.2, -0.6],
            [-0.7, 0.5, -0.3, 0.4],
            [0.3, 0.7, -0.5, -0.2],
            [-0.2, -0.6, 0.8, 0.3],
            [0.6, 0.2, 0.5, -0.7],
            [-0.5, -0.3, -0.7, 0.6],
        ]
        for r in 0 ..< rows {
            let rowAmp = Float(1 + (r % 5)) * 0.2
            for g in 0 ..< (cols / 64) {
                let gAmp = g.isMultiple(of: 2) ? Float(1.0) : Float(0.45)
                for v in 0 ..< 16 {
                    let pat = palette[(r * 7 + g * 3 + v) % palette.count]
                    let base = r * cols + g * 64 + v * 4
                    for lane in 0 ..< 4 {
                        rotRaw[base + lane] = rowAmp * gAmp * pat[lane]
                    }
                }
            }
        }
        let signs = D4S4MathCore.hadamardSigns(columns: cols, seedKey: seedKey)
        let factors = MLXArray(signs, [cols]).asType(.bfloat16)
        let wMLX = FusedKroneckerRHT.blockHadamardInverse(
            MLXArray(rotRaw, [rows, cols]), signs: factors, blockSize: D4S4Constants.hadamardBlockSize)
        eval(wMLX)
        let raw = wMLX.asArray(Float.self)
        let hMLX = eye(cols, dtype: .float32)
        let encoded = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: hMLX, seedKey: seedKey)
        let hostPayload = encoded.toCalibratedPayload(signs: signs)
        var consumed: Set<String> = []
        let decoded = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: .d4s4(layout: .outputInput), prefix: "s", dtype: .float32),
            arrays: hostPayload.serialized(base: "s"), consumed: &consumed)
        eval(decoded)
        let decFlat = decoded.asArray(Float.self)
        #expect(decFlat.allSatisfy { $0.isFinite })
        #expect(Self.cosineSimilarity(raw, decFlat) > 0.98)
        #expect(Self.normalizedMSE(raw, decFlat) < 0.04)
    }

    @Test("D4S4Linear preserves non-zero bias exactly across float32, float16, and bfloat16 on qmv and prefill paths (DJ-1)")
    func biasedLinearPreservesBiasAcrossLoadAndMetal() throws {
        let (rows, cols) = (32, 128)
        let (wMLX, _, hMLX, biasF32) = makeCorrelatedProjectionFixture(rows: rows, cols: cols)
        let encoded = try D4S4HessianEncoder.quantizeProjection(
            weight: wMLX, hessian: hMLX, seedKey: "w48.bias.check")
        let denseW = encoded.storage.values(dtype: .float32)
        eval(denseW)
        let registry = NativeKernelStatusRegistry()
        try D4S4Metal.$registry.withValue(registry) {
            for dtype in [DType.float32, .float16, .bfloat16] {
                let bias = biasF32.asType(dtype)
                let biasedLayer = D4S4Linear(encoded.storage, bias: bias)
                let unbiasedLayer = D4S4Linear(encoded.storage, bias: nil)
                for batch in [1, 6] {
                    let x = MLXArray(
                        (0 ..< batch * cols).map { Float(($0 * 13 + 5) % 29 - 14) / 16.0 },
                        [1, batch, cols]
                    ).asType(dtype)
                    let outBiased = biasedLayer(x)
                    let outUnbiased = unbiasedLayer(x)
                    let ref = matmul(x.asType(.float32), denseW.T) + bias.asType(.float32)
                    eval(outBiased, outUnbiased, ref)
                    let tol: Float = dtype == .float32 ? 2e-4 : (dtype == .float16 ? 4e-3 : 1.2e-2)
                    let scale = max(Float(1.0), abs(ref).max().item(Float.self))
                    let error = try BlockFP8TestFixtures.maxAbsDiff(outBiased, ref)
                    #expect(error <= tol * scale)
                    let delta = (outBiased.asType(.float32) - outUnbiased.asType(.float32)) - bias.asType(.float32)
                    #expect(abs(delta).max().item(Float.self) <= tol * scale)
                }
            }
        }
        if Device.defaultDevice() == .gpu {
            let hits = registry.snapshot().kernels.filter { $0.hitCount > 0 }.map(\.name)
            #expect(hits.contains("basalt_d4s4_qmv"))
            #expect(hits.contains("basalt_d4s4_prefill"))
        }
    }
}

extension W48D4S4DegeneracyFixTests {
    enum TokenizerLayout: CaseIterable, Sendable {
        case full, absent, configOnly, modelOnly
    }

    @Test(
        "TinyModel qwen3Small D4S4 convert -> load -> greedy decode matches BF16 with finite non-degenerate logits and native Metal hits (#228)",
        arguments: TokenizerLayout.allCases
    )
    func tinyQwen3SmallConvertLoadGreedyParity(_ layout: TokenizerLayout) async throws {
        let withTokenizer = layout == .full
        let root = try BlockFP8TestFixtures.makeTempDirectory("w48-d4s4-q3s-\(layout)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (denseDir, teacher) = try exportDenseQwen3Small(under: root, withTokenizer: withTokenizer)
        if layout == .configOnly {
            try Data(#"{"tokenizer_class":"PreTrainedTokenizerFast"}"#.utf8)
                .write(to: denseDir.appending(component: "tokenizer_config.json"))
        } else if layout == .modelOnly {
            try Data([0x0A, 0x00]).write(to: denseDir.appending(component: "tokenizer.model"))
        }
        let d4Dir = root.appending(component: "d4s4")

        let request = ModelConversionRequest(source: denseDir.path, outputId: "local/w48-d4s4", target: .d4s4)
        _ = try await UzuD4S4Converter.convertDirectory(
            request: request, sourceURL: denseDir, outputURL: d4Dir, onProgress: { _ in })

        let report = await ModelInspector().inspect(modelIdOrPath: d4Dir.path)
        #expect(report.intact)
        #expect(report.quantizationMode == "d4s4")
        #expect(report.detectedBitWidth == 2)

        let shard = try #require(try SafetensorsIndexResolver.resolve(in: d4Dir).shardURLs.first)
        let (raw, metadata) = try loadArraysAndMetadata(url: shard)
        let byteCount = try #require(try shard.resourceValues(forKeys: [.fileSizeKey]).fileSize)
        let header = try ModelInspector.readSafetensors(at: shard, fileSize: Int64(byteCount)).get()
        let d4Config = try Data(contentsOf: d4Dir.appending(component: "config.json"))
        let problems = await ModelDeepCheck.loadProblems(
            configuration: d4Config, tensors: header.tensors, metadata: metadata)
        try #require(problems.isEmpty)

        if !withTokenizer {
            try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: d4Dir)
        }
        try await assertTinyQwen3SmallParity(d4Dir: d4Dir, teacher: teacher, raw: raw, metadata: metadata)
    }

    private func exportDenseQwen3Small(
        under root: URL, withTokenizer: Bool
    ) throws -> (url: URL, teacher: any LanguageModel) {
        let denseDir = root.appending(component: "dense")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        let teacher = try TinyModel.make(.qwen3Small)
        var config = try #require(
            try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any])
        config["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: config).write(to: denseDir.appending(component: "config.json"))
        let flat = Dictionary(uniqueKeysWithValues: teacher.parameters().flattened())
        try save(arrays: flat, metadata: ["format": "mlx"], url: denseDir.appending(component: "model.safetensors"))
        if withTokenizer {
            try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: denseDir)
        }
        return (denseDir, teacher)
    }

    private func assertTinyQwen3SmallParity(
        d4Dir: URL, teacher: any LanguageModel, raw: [String: MLXArray], metadata: [String: String]
    ) async throws {
        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]
        let teacherRun = try BlockFP8TestFixtures.runPrefillAndDecode(model: teacher, prompt: prompt, decodeSteps: 4)
        let denseRef = try buildDecodedReferenceModel(raw: raw, metadata: metadata)
        let refRun = try BlockFP8TestFixtures.runPrefillAndDecode(model: denseRef, prompt: prompt, decodeSteps: 4)
        let calibratedTable = try #require(raw["model.layers.0.mlp.down_proj.table"]).asArray(Int8.self)
        #expect(calibratedTable != D4S4Codebook.centered)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: d4Dir)
        try await container.perform { context in
            let d4Layers = context.model.leafModules().flattened().compactMap { $0.1 as? D4S4Linear }
            #expect(d4Layers.count == 2)
            #expect(d4Layers.allSatisfy { $0.hadamardFactors != nil })
            let registry = NativeKernelStatusRegistry()
            let run = try D4S4Metal.$registry.withValue(registry) {
                try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 4)
            }
            if Device.defaultDevice() == .gpu {
                let hits = registry.snapshot().kernels.filter { $0.hitCount > 0 }.map(\.name)
                #expect(hits.contains("basalt_d4s4_qmv"))
                #expect(hits.contains("basalt_d4s4_prefill"))
                #expect(registry.snapshot().kernels.allSatisfy { $0.fallbackCount == 0 })
            }
            #expect(run.prefillFlat.allSatisfy { $0.isFinite })
            #expect(run.decodeFlats.allSatisfy { $0.allSatisfy { $0.isFinite } })
            #expect(Self.standardDeviation(run.prefillFlat) > 1e-3)
            #expect(run.greedyTokens == refRun.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, refRun.prefillFlat) < 1e-3)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, refRun.decodeFlats) < 1e-3)
            #expect(Self.cosineSimilarity(teacherRun.prefillFlat, run.prefillFlat) > 0.88)
            let vocab = 256
            let lastStart = teacherRun.prefillFlat.count - vocab
            let teacherLast = Array(teacherRun.prefillFlat[lastStart...])
            let teacherTop5 = Set(teacherLast.enumerated().sorted { $0.element > $1.element }.prefix(5).map(\.offset))
            #expect(teacherTop5.contains(run.greedyTokens[0]))
        }
    }
}

private extension W48D4S4DegeneracyFixTests {
    func assertThreeWayDequantParity(
        _ encoded: D4S4EncodedProjection, rows: Int, cols: Int
    ) throws -> MLXArray {
        #expect(encoded.codes.shape == [rows, cols / 4] && encoded.codes.dtype == .uint8)
        #expect(encoded.rowScales.shape == [rows] && encoded.rowScales.dtype == .float32)
        #expect(encoded.ladderIndices.shape == [rows, cols / 128] && encoded.ladderIndices.dtype == .uint8)
        #expect(encoded.ladder.shape == [16] && encoded.ladder.dtype == .float16)
        #expect(encoded.table.shape == [256, 4] && encoded.table.dtype == .int8)
        #expect(encoded.hadamardFactors.shape == [cols])

        let storageDeq = encoded.storage.values(dtype: .float32)
        var consumed: Set<String> = []
        let readerDeq = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: .d4s4(layout: .outputInput), prefix: "proj", dtype: .float32),
            arrays: encoded.serialized(base: "proj"), consumed: &consumed)
        #expect(consumed.count == 6)
        eval(storageDeq, readerDeq)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(storageDeq, readerDeq) < 1e-4)

        let payload = D4S4Payload(
            codes: encoded.codes.asArray(UInt8.self),
            rowScales: encoded.rowScales.asArray(Float.self),
            ladderIndices: encoded.ladderIndices.asArray(UInt8.self),
            ladder: encoded.ladder.asType(.float32).asArray(Float.self),
            table: encoded.table.asArray(Int8.self),
            shape: D4S4Shape(rows: rows, columns: cols))
        let cpuRot = MLXArray(try D4S4MathCore.dequantizeRows(payload), [rows, cols])
        let cpuDeq = FusedKroneckerRHT.blockHadamardInverse(
            cpuRot, signs: encoded.hadamardFactors, blockSize: D4S4Constants.hadamardBlockSize)
        eval(cpuDeq)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(storageDeq, cpuDeq) < 1e-4)
        return storageDeq
    }

    func makeCorrelatedProjectionFixture(
        rows: Int, cols: Int
    ) -> (weight: MLXArray, input: MLXArray, hessian: MLXArray, bias: MLXArray) {
        var rng = SplitMix64(seed: 0x48D4_5418_0301)
        func nextSigned() -> Float {
            Float(Double(rng.next() & 0xFFFF) / 32768.0 - 1.0)
        }
        var wRaw = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                wRaw[r * cols + c] = nextSigned() * 0.08
            }
            wRaw[r * cols + (r * 7) % cols] = r.isMultiple(of: 2) ? 0.65 : -0.62
        }
        let samples = 256
        let latentDim = 16
        var basis = [Float](repeating: 0, count: latentDim * cols)
        for m in 0 ..< latentDim {
            for c in 0 ..< cols {
                let chScale: Float = (c == 3 || c == 19 || c == 77) ? 6.0 : (1.0 / Float((c % 32) + 1).squareRoot())
                basis[m * cols + c] = nextSigned() * chScale
            }
        }
        var zRaw = [Float](repeating: 0, count: samples * latentDim)
        for i in 0 ..< zRaw.count { zRaw[i] = nextSigned() }
        var noiseRaw = [Float](repeating: 0, count: samples * cols)
        for i in 0 ..< noiseRaw.count { noiseRaw[i] = nextSigned() * 0.02 }
        let xMLX = matmul(MLXArray(zRaw, [samples, latentDim]), MLXArray(basis, [latentDim, cols]))
            + MLXArray(noiseRaw, [samples, cols])
        let hMLX = matmul(xMLX.T, xMLX) * (Float(1.0) / Float(samples))
        let bias = MLXArray((0 ..< rows).map { Float(($0 % 9) - 4) * 0.125 }, [rows])
        let wMLX = MLXArray(wRaw, [rows, cols])
        eval(wMLX, xMLX, hMLX, bias)
        return (wMLX, xMLX, hMLX, bias)
    }

    func buildDecodedReferenceModel(raw: [String: MLXArray], metadata: [String: String]) throws -> any LanguageModel {
        var dense = raw
        var consumed: Set<String> = []
        var packedKeys: Set<String> = []
        for (prefix, spec) in try UzuCheckpointConfigDetector.parseMetadataSpecs(metadata) {
            let request = UzuMatrixDecodeRequest(
                spec: spec, prefix: prefix, dtype: .float32,
                preserveInputOutputForEmbedding: spec.layout == .inputOutput)
            let key = prefix + ".weight"
            dense[key] = try UzuCheckpointReader.decodeSpecMatrix(request, arrays: raw, consumed: &consumed)
            packedKeys.insert(key)
        }
        try #require(!consumed.isEmpty)
        for key in consumed { dense.removeValue(forKey: key) }
        let model = try TinyModel.make(.qwen3Small)
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        try W39DenseAccumulation.install(dense.filter { packedKeys.contains($0.key) }, in: model)
        try model.prepare()
        return model
    }

    static func normalizedMSE(_ reference: [Float], _ actual: [Float]) -> Double {
        guard !reference.isEmpty, reference.count == actual.count else { return .infinity }
        var errSq = 0.0
        var refSq = 0.0
        for i in 0 ..< reference.count {
            let r = Double(reference[i])
            let d = r - Double(actual[i])
            errSq += d * d
            refSq += r * r
        }
        return refSq > 0 ? errSq / refSq : .infinity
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

    static func standardDeviation(_ values: [Float]) -> Double {
        guard !values.isEmpty else { return 0 }
        let mean = values.reduce(0.0) { $0 + Double($1) } / Double(values.count)
        let variance = values.reduce(0.0) { acc, val in
            let d = Double(val) - mean
            return acc + d * d
        } / Double(values.count)
        return variance.squareRoot()
    }
}

extension W48D4S4DegeneracyFixTests {
    @Test("Calibration validates tokenizer ids before both full and short batches", arguments: [1, 8, 256, 257])
    func calibrationChecksTokenIDs(_ count: Int) throws {
        let config = D4S4HessianConfig()
        var ids = Array(repeating: 127, count: count)
        let good = try D4S4HessianEncoder.calibrationTokenBatches(ids, vocabSize: 128, config: config)
        if count < 8 {
            #expect(good.count == 4)
            #expect(good.allSatisfy { $0.count == 32 && $0.allSatisfy { (1 ..< 128).contains($0) } })
        } else {
            #expect(good == [Array(repeating: 127, count: min(count, 256))])
        }
        for invalid in [-1, 128, Int(Int32.max) + 1, Int.max] {
            ids[count - 1] = invalid
            #expect(throws: BasaltError.self) {
                try D4S4HessianEncoder.calibrationTokenBatches(ids, vocabSize: 128, config: config)
            }
        }
    }

    @Test("D4S4 token chunks keep order and discard only the validated remainder")
    func calibrationChunks() throws {
        var config = D4S4HessianConfig()
        config.calibrationBatches = 2
        config.calibrationSeqLen = 4
        let batches = try D4S4HessianEncoder.calibrationTokenBatches(Array(0 ..< 11), vocabSize: 11, config: config)
        #expect(batches == [[0, 1, 2, 3], [4, 5, 6, 7]])
        for invalid in [0, 1, Int.max] {
            #expect(throws: BasaltError.self) {
                try D4S4HessianEncoder.calibrationTokenBatches([], vocabSize: invalid, config: config)
            }
        }
    }
}
