import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("D4S4 quality parity, shell oracle, Hadamard incoherence, and TinyModel round-trip (#1803)", .serialized)
struct W42D4S4QualityParityTests {
    @Test("Centered D4 codebook preserves exact shell squared norms, zero shell mean, uniqueness, and deterministic Hadamard signs")
    func centeredCodebookShellsAndDeterministicSigns() throws {
        let table = D4S4Codebook.centered
        try #require(table.count == D4S4Constants.codebookSize * D4S4Constants.valuesPerCode)
        let points = stride(from: 0, to: table.count, by: 4).map {
            SIMD4<Int>(Int(table[$0]), Int(table[$0 + 1]), Int(table[$0 + 2]), Int(table[$0 + 3]))
        }
        #expect(Set(points).count == D4S4Constants.codebookSize)
        #expect(points[0] == .zero)
        let shellBounds = [0, 1, 25, 49, 145, 169, 256]
        for shell in 0 ..< 6 {
            let slice = points[shellBounds[shell] ..< shellBounds[shell + 1]]
            var sum = SIMD4<Int>.zero
            for point in slice {
                let normSq = point.x * point.x + point.y * point.y + point.z * point.z + point.w * point.w
                #expect(normSq == 2 * shell)
                #expect((point.x + point.y + point.z + point.w).isMultiple(of: 2))
                sum &+= point
            }
            #expect(sum == .zero)
        }
        let s1 = D4S4MathCore.hadamardSigns(columns: 128, seedKey: "model.layers.0.mlp.down_proj")
        let s2 = D4S4MathCore.hadamardSigns(columns: 128, seedKey: "model.layers.0.mlp.down_proj")
        let s3 = D4S4MathCore.hadamardSigns(columns: 128, seedKey: "model.layers.1.mlp.down_proj")
        #expect(s1 == s2)
        #expect(s1 != s3)
        #expect(s1.count == 128 && s1.allSatisfy { $0 == 1.0 || $0 == -1.0 })
    }

    @Test("D4S4LadderSearch and refined row-scale search match brute-force 256-codeword MSE oracle within 1e-5")
    func ladderSearchMatchesBruteForceOracleOnOutlierRows() throws {
        let rows = 4
        let cols = 256
        var weights = [Float](repeating: 0, count: rows * cols)
        for row in 0 ..< rows {
            for col in 0 ..< cols {
                let idx = row * cols + col
                let base = Float(((idx * 37 + row * 19 + 11) % 101) - 50) / 1_200.0
                weights[idx] = base
            }
            weights[row * cols + row * 17 + 3] = row.isMultiple(of: 2) ? 2.4 : -2.2
        }
        let payload = try D4S4MathCore.quantizeRows(weights, rows: rows, columns: cols)
        let decoded = try D4S4MathCore.dequantizeRows(payload)
        let groupsPerRow = cols / D4S4Constants.columnsPerLadderScale
        var totalObserved = 0.0
        var totalPeakFloored = 0.0
        for row in 0 ..< rows {
            let rowStart = row * cols
            let rowPeak = try #require(weights[rowStart ..< rowStart + cols].map(abs).max())
            let flooredScale = rowPeak / 3.0
            for group in 0 ..< groupsPerRow {
                let start = rowStart + group * D4S4Constants.columnsPerLadderScale
                let block = weights[start ..< start + D4S4Constants.columnsPerLadderScale]
                let optimum = try #require(payload.ladder.map {
                    Self.bruteForceGroupSSE(block, step: payload.rowScales[row] * $0, table: payload.table)
                }.min())
                let observed = zip(block, decoded[start ..< start + D4S4Constants.columnsPerLadderScale]).reduce(0.0) { acc, pair in
                    let delta = Double(pair.0) - Double(pair.1)
                    return acc + delta * delta
                }
                #expect(abs(observed - optimum) < 1e-5)
                totalObserved += observed
                let flooredBest = try #require(payload.ladder.map {
                    Self.bruteForceGroupSSE(block, step: flooredScale * $0, table: payload.table)
                }.min())
                totalPeakFloored += flooredBest
            }
        }
        #expect(totalObserved <= totalPeakFloored + 1e-5)
    }

    @Test("Heavy-tailed outlier matrix achieves high cosine similarity and exact Metal vs CPU dequant parity")
    func heavyTailedOutlierReconstructionAndMetalParity() throws {
        let rows = 32
        let cols = 256
        var raw = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let phase = Float((r * 131 + c * 43 + 7) % 199 - 99) / 220.0
                raw[r * cols + c] = phase
            }
            raw[r * cols + (r * 7) % cols] = r.isMultiple(of: 2) ? 4.5 : -4.2
            raw[r * cols + (r * 11 + 64) % cols] = r.isMultiple(of: 2) ? -3.8 : 3.6
        }
        let unrotPayload = try D4S4MathCore.quantizeRows(raw, rows: rows, columns: cols)
        let unrotDecoded = try D4S4MathCore.dequantizeRows(unrotPayload)
        let unrotCos = Self.cosineSimilarity(raw, unrotDecoded)
        #expect(unrotCos > 0.90)

        let signs = D4S4MathCore.hadamardSigns(columns: cols, seedKey: "w42.heavy.outlier")
        let factors = MLXArray(signs, [cols]).asType(.bfloat16)
        let weightMLX = MLXArray(raw, [rows, cols])
        let rotated = FusedKroneckerRHT.blockHadamardForward(
            weightMLX, signs: factors, blockSize: D4S4Constants.hadamardBlockSize)
        eval(rotated)
        let rotPayload = try D4S4MathCore.quantizeRows(rotated.asArray(Float.self), rows: rows, columns: cols)
        let storage = D4S4Storage(
            codes: MLXArray(rotPayload.codes, [rows, cols / D4S4Constants.valuesPerCode]),
            rowScales: MLXArray(rotPayload.rowScales, [rows]),
            indices: MLXArray(rotPayload.ladderIndices, [rows, cols / D4S4Constants.columnsPerLadderIndexByte]),
            ladder: MLXArray(rotPayload.ladder.map(Float16.init), [D4S4Constants.ladderSize]),
            table: MLXArray(rotPayload.table, [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode]),
            hadamardFactors: factors)
        let reconstructed = storage.values(dtype: .float32)
        eval(reconstructed)
        let rotDecoded = reconstructed.asArray(Float.self)
        let rotCos = Self.cosineSimilarity(raw, rotDecoded)
        #expect(rotCos > 0.93)
        #expect(Self.meanSquaredError(raw, rotDecoded) < Self.meanSquaredError(raw, unrotDecoded))

        try verifyRotatedMetalParity(storage: storage, denseReference: reconstructed, cols: cols)
    }

    @Test("UzuD4S4Converter protects hybrid GDN gates, vision towers, embeddings, MoE routers, and FP32 A_log")
    func eligibilityGuardsAndHybridQwen35Preservation() async throws {
        let protected = [
            "language_model.model.embed_tokens.weight",
            "lm_head.weight",
            "language_model.model.layers.0.linear_attn.in_proj_a.weight",
            "language_model.model.layers.0.linear_attn.in_proj_b.weight",
            "language_model.model.layers.0.linear_attn.in_proj_ba.weight",
            "language_model.model.layers.0.linear_attn.conv1d.weight",
            "language_model.model.layers.0.mlp.gate.weight",
            "language_model.model.layers.0.mlp.shared_expert_gate.weight",
            "language_model.model.layers.0.input_layernorm.weight",
            "vision_tower.pos_embed.weight",
            "vision_tower.blocks.0.mlp.linear_fc1.weight",
            "model.layers.0.altup.prediction_coefs.weight",
        ]
        for key in protected {
            #expect(!UzuD4S4Converter.isEligibleD4S4Weight(key: key, shape: [64, 256], dtype: "BF16"))
        }
        let eligible = [
            "language_model.model.layers.0.mlp.down_proj.weight",
            "language_model.model.layers.0.mlp.gate_proj.weight",
            "language_model.model.layers.0.mlp.up_proj.weight",
            "language_model.model.layers.0.linear_attn.in_proj_qkv.weight",
            "language_model.model.layers.0.linear_attn.in_proj_z.weight",
            "language_model.model.layers.0.linear_attn.out_proj.weight",
            "language_model.model.layers.3.self_attn.q_proj.weight",
            "language_model.model.layers.3.self_attn.o_proj.weight",
            "model.layers.0.conv.in_proj.weight",
            "model.layers.0.conv.out_proj.weight",
        ]
        for key in eligible {
            #expect(UzuD4S4Converter.isEligibleD4S4Weight(key: key, shape: [64, 256], dtype: "BF16"))
        }

        let root = try BlockFP8TestFixtures.makeTempDirectory("w42-qwen35-guard")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen35, under: root)
        let d4Dir = root.appending(component: "d4s4")
        let req = ModelConversionRequest(source: source.path, outputId: "local/q35-d4", target: .d4s4)
        _ = try await UzuD4S4Converter.convertDirectory(
            request: req, sourceURL: source, outputURL: d4Dir, onProgress: { _ in })
        let shard = try #require(try SafetensorsIndexResolver.resolve(in: d4Dir).shardURLs.first)
        let (stored, _) = try loadArraysAndMetadata(url: shard)
        let aLog = try #require(stored["model.layers.0.linear_attn.A_log"])
        #expect(aLog.dtype == .float32)
        #expect(stored["model.layers.0.linear_attn.in_proj_a.codes"] == nil)
        #expect(stored["model.layers.0.linear_attn.in_proj_b.codes"] == nil)
        #expect(stored["model.layers.0.mlp.down_proj.output_hadamard_factors"] != nil)

        let denseBack = root.appending(component: "dense-back")
        _ = try await UzuCheckpointReader.exportCanonicalDense(from: d4Dir, to: denseBack, dtype: .bfloat16)
        let backShard = try #require(try SafetensorsIndexResolver.resolve(in: denseBack).shardURLs.first)
        let backArrays = try loadArrays(url: backShard)
        #expect(backArrays["model.layers.0.linear_attn.A_log"] != nil)
    }
}

extension W42D4S4QualityParityTests {
    @Test(
        "Full TinyModel Qwen3 dense and 4-bit quantized sources round-trip through D4S4 with finite logits, cosine > 0.90, and Metal parity",
        arguments: [false, true]
    )
    func tinyQwen3DenseAndQuantizedRoundTripParity(quantizedSource: Bool) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("w42-q3-rt-\(quantizedSource)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (sourceDir, teacher) = try makeQwen3Source(quantized: quantizedSource, under: root)
        let d4Dir = root.appending(component: "d4s4")
        let request = ModelConversionRequest(source: sourceDir.path, outputId: "local/q3-d4", target: .d4s4)
        _ = try await UzuD4S4Converter.convertDirectory(
            request: request, sourceURL: sourceDir, outputURL: d4Dir, onProgress: { _ in })

        let shard = try #require(try SafetensorsIndexResolver.resolve(in: d4Dir).shardURLs.first)
        let (raw, metadata) = try loadArraysAndMetadata(url: shard)
        let byteCount = try #require(try shard.resourceValues(forKeys: [.fileSizeKey]).fileSize)
        let header = try ModelInspector.readSafetensors(at: shard, fileSize: Int64(byteCount)).get()
        let configData = try Data(contentsOf: d4Dir.appending(component: "config.json"))
        let problems = await ModelDeepCheck.loadProblems(
            configuration: configData, tensors: header.tensors, metadata: metadata)
        try #require(problems.isEmpty)

        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]
        let teacherRun = try BlockFP8TestFixtures.runPrefillAndDecode(model: teacher, prompt: prompt, decodeSteps: 3)
        let denseRef = try buildDecodedReferenceModel(raw: raw, metadata: metadata)
        let refRun = try BlockFP8TestFixtures.runPrefillAndDecode(model: denseRef, prompt: prompt, decodeSteps: 3)

        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: d4Dir)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: d4Dir)
        try await container.perform { context in
            let leaves = context.model.leafModules().flattened()
            let d4Layers = leaves.compactMap { $0.1 as? D4S4Linear }
            #expect(d4Layers.count == 4)
            #expect(d4Layers.allSatisfy { $0.hadamardFactors != nil })
            let registry = NativeKernelStatusRegistry()
            let run = try D4S4Metal.$registry.withValue(registry) {
                try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            }
            if Device.defaultDevice() == .gpu {
                let hits = registry.snapshot().kernels.filter { $0.hitCount > 0 }.map(\.name)
                #expect(hits.contains("basalt_d4s4_qmv"))
                #expect(hits.contains("basalt_d4s4_prefill"))
                #expect(registry.snapshot().kernels.allSatisfy { $0.fallbackCount == 0 })
            }
            #expect(run.prefillFlat.allSatisfy { $0.isFinite })
            #expect(run.decodeFlats.allSatisfy { $0.allSatisfy { $0.isFinite } })
            #expect(Self.cosineSimilarity(teacherRun.prefillFlat, run.prefillFlat) > 0.90)
            #expect(run.greedyTokens == refRun.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, refRun.prefillFlat) < 1e-3)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, refRun.decodeFlats) < 1e-3)
        }
    }

    @Test("D4S4NativeLoader preserves legacy unrotated lattice compatibility and rejects invalid Hadamard factors")
    func legacyLatticeCompatibilityAndHadamardValidation() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("w42-legacy-d4")
        defer { try? FileManager.default.removeItem(at: root) }
        let (sourceDir, _) = try makeQwen3Source(quantized: false, under: root)
        let d4Dir = root.appending(component: "d4s4")
        let request = ModelConversionRequest(source: sourceDir.path, outputId: "local/legacy", target: .d4s4)
        _ = try await UzuD4S4Converter.convertDirectory(
            request: request, sourceURL: sourceDir, outputURL: d4Dir, onProgress: { _ in })
        let shard = try #require(try SafetensorsIndexResolver.resolve(in: d4Dir).shardURLs.first)
        let (raw, metadata) = try loadArraysAndMetadata(url: shard)
        let path = "model.layers.0.mlp.down_proj"

        let latticeSpec = String(
            decoding: try JSONEncoder().encode(UzuWeightMatrixSpec.lattice(kind: "d4", layout: .outputInput)),
            as: UTF8.self)
        var legacyMeta = metadata
        var legacyRaw = raw
        for key in metadata.keys where key.hasSuffix(".spec") {
            let prefix = String(key.dropLast(".spec".count))
            legacyMeta[key] = latticeSpec
            legacyRaw.removeValue(forKey: prefix + ".output_hadamard_factors")
        }
        let legacyModel = try TinyModel.make(.qwen3)
        let preparedLegacy = try D4S4NativeLoader.prepareWeights(
            legacyRaw, metadata: legacyMeta, model: legacyModel, dtype: .bfloat16)
        try legacyModel.update(parameters: ModuleParameters.unflattened(preparedLegacy), verify: [.all])
        let legacyLayer = try #require(legacyModel.leafModules().flattened().first { $0.0 == path }?.1 as? D4S4Linear)
        #expect(legacyLayer.hadamardFactors == nil)

        var unexpectedFactors = legacyRaw
        unexpectedFactors[path + ".output_hadamard_factors"] = raw[path + ".output_hadamard_factors"]
        let rejectModel = try TinyModel.make(.qwen3)
        #expect(throws: BasaltError.self) {
            _ = try D4S4NativeLoader.prepareWeights(
                unexpectedFactors, metadata: legacyMeta, model: rejectModel, dtype: .bfloat16)
        }
        var nonUnitFactors = raw
        nonUnitFactors[path + ".output_hadamard_factors"] = MLXArray([Float](repeating: 2.0, count: 128), [128])
        #expect(throws: BasaltError.self) {
            _ = try D4S4NativeLoader.prepareWeights(
                nonUnitFactors, metadata: metadata, model: rejectModel, dtype: .bfloat16)
        }
        var int8Factors = raw
        for key in metadata.keys where key.hasSuffix(".spec") {
            let prefix = String(key.dropLast(".spec".count))
            let orig = try #require(raw[prefix + ".output_hadamard_factors"])
            int8Factors[prefix + ".output_hadamard_factors"] = orig.asType(.int8)
        }
        let int8Model = try TinyModel.make(.qwen3)
        let preparedInt8 = try D4S4NativeLoader.prepareWeights(
            int8Factors, metadata: metadata, model: int8Model, dtype: .bfloat16)
        try int8Model.update(parameters: ModuleParameters.unflattened(preparedInt8), verify: [.all])
        let int8Layer = try #require(int8Model.leafModules().flattened().first { $0.0 == path }?.1 as? D4S4Linear)
        #expect(int8Layer.hadamardFactors?.dtype == .bfloat16)
    }
}

extension W42D4S4QualityParityTests {
    private func verifyRotatedMetalParity(storage: D4S4Storage, denseReference: MLXArray, cols: Int) throws {
        let layer = D4S4Linear(storage, bias: nil)
        let registry = NativeKernelStatusRegistry()
        try D4S4Metal.$registry.withValue(registry) {
            for dtype in [DType.float32, .float16, .bfloat16] {
                for batchRows in [1, 4, 9] {
                    let x = MLXArray((0 ..< batchRows * cols).map { Float(($0 * 11) % 29 - 14) / 16.0 }, [1, batchRows, cols]).asType(dtype)
                    let gpuOut = layer(x)
                    let cpuRef = matmul(x.asType(.float32), denseReference.T).asType(dtype)
                    let diff = try BlockFP8TestFixtures.maxAbsDiff(gpuOut, cpuRef)
                    let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 2e-3 : 5e-3)
                    #expect(diff <= tol * max(1, abs(cpuRef.asType(.float32)).max().item(Float.self)))
                }
            }
        }
        if Device.defaultDevice() == .gpu {
            let hits = registry.snapshot().kernels.filter { $0.hitCount > 0 }.map(\.name)
            #expect(hits.contains("basalt_d4s4_qmv"))
            #expect(hits.contains("basalt_d4s4_prefill"))
        }
    }

    private func makeQwen3Source(quantized: Bool, under root: URL) throws -> (URL, any LanguageModel) {
        let denseDir = root.appending(component: "qwen3-dense")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        var config = try #require(
            try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3.config.utf8)) as? [String: Any])
        config["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: config).write(to: denseDir.appending(component: "config.json"))
        let model = try TinyModel.make(.qwen3)
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: arrays, metadata: ["format": "mlx"], url: denseDir.appending(component: "model.safetensors"))
        guard quantized else { return (denseDir, model) }
        let affineDir = root.appending(component: "qwen3-affine4")
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 64)).run(source: denseDir, output: affineDir)
        let detected = try UniversalSourceReader.detect(at: affineDir)
        try #require(detected.format == "affine:4:64")
        return (affineDir, model)
    }

    private func buildDecodedReferenceModel(raw: [String: MLXArray], metadata: [String: String]) throws -> any LanguageModel {
        var dense = raw
        var consumed: Set<String> = []
        var packedKeys: Set<String> = []
        for (prefix, spec) in try UzuCheckpointConfigDetector.parseMetadataSpecs(metadata) {
            let request = UzuMatrixDecodeRequest(
                spec: spec, prefix: prefix, dtype: .float32, preserveInputOutputForEmbedding: spec.layout == .inputOutput)
            let key = prefix + ".weight"
            dense[key] = try UzuCheckpointReader.decodeSpecMatrix(request, arrays: raw, consumed: &consumed)
            packedKeys.insert(key)
        }
        try #require(!consumed.isEmpty)
        for key in consumed { dense.removeValue(forKey: key) }
        let model = try TinyModel.make(.qwen3)
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        try W39DenseAccumulation.install(dense.filter { packedKeys.contains($0.key) }, in: model)
        try model.prepare()
        return model
    }

    private static func bruteForceGroupSSE(_ block: ArraySlice<Float>, step: Float, table: [Int8]) -> Double {
        var sum = 0.0
        for base in stride(from: block.startIndex, to: block.endIndex, by: 4) {
            var best = Double.infinity
            for point in stride(from: 0, to: table.count, by: 4) {
                var cost = 0.0
                for lane in 0 ..< 4 {
                    let delta = Double(block[base + lane]) - Double(step) * Double(table[point + lane])
                    cost += delta * delta
                }
                best = min(best, cost)
            }
            sum += best
        }
        return sum
    }

    private static func meanSquaredError(_ lhs: [Float], _ rhs: [Float]) -> Double {
        guard !lhs.isEmpty, lhs.count == rhs.count else { return .infinity }
        let sum = zip(lhs, rhs).reduce(0.0) { acc, pair in
            let delta = Double(pair.0) - Double(pair.1)
            return acc + delta * delta
        }
        return sum / Double(lhs.count)
    }

    private static func cosineSimilarity(_ lhs: [Float], _ rhs: [Float]) -> Double {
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
}

extension W42D4S4QualityParityTests {
    @Test("D4S4 row blocks preserve serial payloads across the last partial block")
    func rowBlocksPreservePayload() async throws {
        let rows = 173
        let columns = 384
        var weights = (0 ..< rows * columns).map { Float(($0 * 37) % 521 - 260) / 512 }
        for start in stride(from: 0, to: weights.count, by: columns) {
            weights[start] = Float(start / columns)
        }
        let serial = try D4S4MathCore.quantizeRows(weights, rows: rows, columns: columns)
        let blocked = try await D4S4MathCore.quantizeRowBlocks(weights, rows: rows, columns: columns)
        #expect(serial == blocked)
        #expect(serial.rowScales.map(\.bitPattern) == blocked.rowScales.map(\.bitPattern))
        weights[weights.count - 1] = .infinity
        await #expect(throws: BasaltError.self) {
            _ = try await D4S4MathCore.quantizeRowBlocks(weights, rows: rows, columns: columns)
        }
    }

    @Test("D4S4 host encoding rejects malformed geometry and respects cancellation")
    func rowBlocksValidateBeforeSplitting() async {
        await #expect(throws: BasaltError.self) {
            _ = try await D4S4MathCore.quantizeRowBlocks([], rows: .max, columns: 128)
        }
        await #expect(throws: BasaltError.self) {
            _ = try await D4S4MathCore.quantizeRowBlocks([], rows: 1, columns: 0)
        }
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await D4S4MathCore.quantizeRowBlocks(.init(repeating: 0, count: 128), rows: 1, columns: 128)
        }
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
    }
}
