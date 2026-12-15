import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private final class LAMQNestedTestLinear: Linear {
    let packed: LAMQNestedPackedWeight
    var activeBits: Int

    init(weight: MLXArray, bias: MLXArray?, seed: UInt64, activeBits: Int = 4) throws {
        var cfg = LAMQNestedQuantConfig()
        cfg.rhtSeed = seed
        self.packed = try LAMQNestedMultiRateWeights.quantize(weight, bias: bias, config: cfg)
        self.activeBits = activeBits
        super.init(weight: packed.bitPlanes, bias: bias)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let y = try? packed.linearForward(x: x, bits: activeBits) else {
            preconditionFailure("nested linearForward failed in test layer")
        }
        return y
    }
}

@Suite("LAMQ Nested Multi-Rate 4->3->2 bpw Weights (#1404)", .serialized)
struct LAMQNestedMultiRateWeightsTests {
    @Test("Gaussian compander symmetry, ndtri/CDF round-trip, MSE monotonicity, and nested tables")
    func companderPropertiesAndMSEMonotonicity() {
        for z in [-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0] {
            let p = LAMQNestedMultiRateWeights.normalCDF(z)
            let roundTrip = LAMQNestedMultiRateWeights.ndtri(p)
            #expect(abs(roundTrip - z) < 1e-10)
        }
        var mses: [Int: Double] = [:]
        for bits in [2, 3, 4] {
            let bounds = LAMQNestedMultiRateWeights.companderBounds(bits: bits)
            let levels = LAMQNestedMultiRateWeights.companderLevels(bits: bits)
            let count = 1 << bits
            #expect(bounds.count == count + 1)
            #expect(bounds.first == -.infinity && bounds.last == .infinity)
            #expect(levels.count == count)
            for i in 0 ..< count {
                #expect(bounds[i] < bounds[i + 1])
                #expect(abs(levels[i] + levels[count - 1 - i]) < 1e-12)
                if i + 1 < count {
                    #expect(levels[i] < levels[i + 1])
                }
            }
            mses[bits] = LAMQNestedMultiRateWeights.gaussianMSE(bounds: bounds, levels: levels)
        }
        let mse4 = mses[4] ?? 1.0
        let mse3 = mses[3] ?? 1.0
        let mse2 = mses[2] ?? 1.0
        #expect(mse4 < mse3 && mse3 < mse2)
        #expect(mse4 < 0.015 && mse3 < 0.05 && mse2 < 0.16)

        let tables = LAMQNestedMultiRateWeights.nestedTables(top: 4, rates: [4, 3, 2])
        eval(tables)
        #expect(tables.shape == [3, 16])
        let flat = tables.asArray(Float.self)
        let lv3 = LAMQNestedMultiRateWeights.companderLevels(bits: 3)
        let lv2 = LAMQNestedMultiRateWeights.companderLevels(bits: 2)
        for idx in 0 ..< 16 {
            #expect(abs(flat[16 + idx] - Float(lv3[idx >> 1])) < 1e-6)
            #expect(abs(flat[32 + idx] - Float(lv2[idx >> 2])) < 1e-6)
        }
    }

    @Test("Single-checkpoint readTop(bits: 4/3/2/1) is bit-exact with idx >> (4 - bits)",
          arguments: [(4, 13), (6, 64), (3, 72)])
    func readTopBitPlaneInvariance(rows: Int, cols: Int) throws {
        let vals = (0 ..< (rows * cols)).map { UInt8(($0 * 11 + 5) % 16) }
        let raw = MLXArray(vals, [rows, cols])
        let planes = try LAMQNestedMultiRateWeights.packBitPlanes(raw, topBits: 4)
        let scales = MLXArray.ones([rows], dtype: .float16)
        let packed = LAMQNestedPackedWeight(bitPlanes: planes, scales: scales, columns: cols)
        for bits in [4, 3, 2, 1] {
            let truncated = try packed.readTop(bits: bits)
            let sliced = try packed.sliceTopPlanes(bits: bits)
            eval(truncated, sliced)
            #expect(truncated.shape == [rows, cols])
            #expect(sliced.shape == [rows, bits, (cols + 7) / 8])
            let expected = vals.map { $0 >> UInt8(4 - bits) }
            #expect(truncated.asArray(UInt8.self) == expected)
        }
        for badBits in [0, 5, -1] {
            #expect(throws: BasaltError.self) { _ = try packed.readTop(bits: badBits) }
            #expect(throws: BasaltError.self) { _ = try packed.sliceTopPlanes(bits: badBits) }
        }
    }

    @Test("multirateSweep with Hessian reduces weighted objective over RTN and matches diagonal reference")
    func multirateSweepConvergence() throws {
        let rows = 12
        let cols = 32
        let x = withRandomState(MLXRandom.RandomState(seed: 1404)) { MLXRandom.normal([rows, cols]) }
        let act = withRandomState(MLXRandom.RandomState(seed: 1405)) { MLXRandom.normal([64, cols]) }
        let h = matmul(act.T, act) / Float(64)
        let tables = LAMQNestedMultiRateWeights.nestedTables(top: 4, rates: [4, 3, 2])
        let weights = [0.5, 0.3, 0.2]

        let idxRTN = try LAMQNestedMultiRateWeights.multirateSweep(
            matrix: x, hessian: nil, tables: tables, weights: weights)
        let idxLDLQ = try LAMQNestedMultiRateWeights.multirateSweep(
            matrix: x, hessian: h, tables: tables, weights: weights)
        let errRTN = weightedHessianError(x: x, hessian: h, tables: tables, indices: idxRTN, weights: weights)
        let errLDLQ = weightedHessianError(x: x, hessian: h, tables: tables, indices: idxLDLQ, weights: weights)
        #expect(errLDLQ.isFinite && errRTN.isFinite && errLDLQ < errRTN)

        let idxEye = try LAMQNestedMultiRateWeights.multirateSweep(
            matrix: x, hessian: MLXArray.eye(cols, dtype: .float32), tables: tables, weights: weights)
        eval(idxRTN, idxEye)
        #expect(idxRTN.asArray(UInt8.self) == idxEye.asArray(UInt8.self))

        let idx4Only = try LAMQNestedMultiRateWeights.multirateSweep(
            matrix: x, hessian: h, tables: tables, weights: [1.0, 0.0, 0.0])
        let idx2Only = try LAMQNestedMultiRateWeights.multirateSweep(
            matrix: x, hessian: h, tables: tables, weights: [0.0, 0.0, 1.0])
        let err4On4 = rateHessianError(x: x, hessian: h, tableRow: tables[0], indices: idx4Only)
        let err4On2 = rateHessianError(x: x, hessian: h, tableRow: tables[0], indices: idx2Only)
        let err2On2 = rateHessianError(x: x, hessian: h, tableRow: tables[2], indices: idx2Only)
        let err2On4 = rateHessianError(x: x, hessian: h, tableRow: tables[2], indices: idx4Only)
        #expect(err4On4 <= err4On2 && err2On2 <= err2On4)
    }

    @Test("CPU vs GPU parity for nested quantize, dequantize, and linearForward across 4/3/2 bpw")
    func cpuVsGpuParity() throws {
        let w = withRandomState(MLXRandom.RandomState(seed: 42)) { MLXRandom.normal([24, 64]) }
        let bias = withRandomState(MLXRandom.RandomState(seed: 43)) { MLXRandom.normal([24]) }
        let x = withRandomState(MLXRandom.RandomState(seed: 44)) { MLXRandom.normal([3, 5, 64]) }
        let hAct = withRandomState(MLXRandom.RandomState(seed: 45)) { MLXRandom.normal([128, 64]) }
        let h = matmul(hAct.T, hAct) / Float(128)
        var cfg = LAMQNestedQuantConfig()
        cfg.rhtSeed = 1337
        let gpuPacked = try LAMQNestedMultiRateWeights.quantize(w, hessian: h, bias: bias, config: cfg)
        let cpuPacked = try Device.withDefaultDevice(.cpu) {
            try LAMQNestedMultiRateWeights.quantize(w, hessian: h, bias: bias, config: cfg)
        }
        eval(gpuPacked.bitPlanes, cpuPacked.bitPlanes, gpuPacked.scales, cpuPacked.scales)
        #expect(gpuPacked.bitPlanes.asArray(UInt8.self) == cpuPacked.bitPlanes.asArray(UInt8.self))

        for bits in [4, 3, 2] {
            let gpuDeq = try gpuPacked.dequantize(bits: bits, dtype: .float32)
            let cpuDeq = try Device.withDefaultDevice(.cpu) {
                try cpuPacked.dequantize(bits: bits, dtype: .float32)
            }
            let gpuOut = try gpuPacked.linearForward(x: x, bits: bits)
            let cpuOut = try Device.withDefaultDevice(.cpu) {
                try cpuPacked.linearForward(x: x, bits: bits)
            }
            let refOut = matmul(x, gpuDeq.T) + bias
            eval(gpuDeq, cpuDeq, gpuOut, cpuOut, refOut)
            #expect(maxAbsDiff(gpuDeq, cpuDeq) < 1e-4)
            #expect(maxAbsDiff(gpuOut, cpuOut) < 1e-4)
            #expect(maxAbsDiff(gpuOut, refOut) < 1e-4)
        }
    }

    @Test("TinyModel(.qwen3Small) nested 4->3->2 bpw matches dequantized dense logits and greedy tokens (#228)")
    func tinyModelQwen3Parity() throws {
        let quantizedModel = try TinyModel.make(.qwen3Small)
        var nestedLayers: [LAMQNestedTestLinear] = []
        var baseLinearWeights: [String: (MLXArray, MLXArray?)] = [:]
        try swapLinears(in: quantizedModel) { path, linear in
            guard path != "lm_head", linear.weight.dim(1).isMultiple(of: 8) else { return linear }
            baseLinearWeights[path] = (linear.weight, linear.bias)
            let layer = try LAMQNestedTestLinear(weight: linear.weight, bias: linear.bias, seed: 228)
            nestedLayers.append(layer)
            return layer
        }
        quantizedModel.train(false)

        let prompt = MLXArray([Int32(3), 17, 42, 9])[.newAxis]
        let decodeStep = MLXArray([Int32(19)])[.newAxis]
        let baseModel = try TinyModel.make(.qwen3Small)
        try swapLinears(in: baseModel) { path, linear in
            guard let pair = baseLinearWeights[path] else { return linear }
            return Linear(weight: pair.0, bias: pair.1)
        }
        baseModel.train(false)
        let baseLogits = baseModel(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
        eval(baseLogits)

        var rateDiffs: [Int: Float] = [:]
        for bits in [4, 3, 2] {
            for layer in nestedLayers { layer.activeBits = bits }
            quantizedModel.invalidateCompiledTraces()
            let refModel = try TinyModel.make(.qwen3Small)
            var idx = 0
            try swapLinears(in: refModel) { path, linear in
                guard baseLinearWeights[path] != nil else { return linear }
                let decoded = try nestedLayers[idx].packed.dequantize(bits: bits, dtype: .float32)
                idx += 1
                return Linear(weight: decoded, bias: linear.bias)
            }
            refModel.train(false)
            let qPrefill = quantizedModel(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            let rPrefill = refModel(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            let qDecode = quantizedModel(LMInput.Text(tokens: decodeStep), cache: nil, state: nil).logits.asType(.float32)
            let rDecode = refModel(LMInput.Text(tokens: decodeStep), cache: nil, state: nil).logits.asType(.float32)
            eval(qPrefill, rPrefill, qDecode, rDecode)
            #expect(maxAbsDiff(qPrefill, rPrefill) < 5e-2)
            #expect(maxAbsDiff(qDecode, rDecode) < 5e-2)
            #expect(argMax(qPrefill, axis: -1).asArray(Int32.self) == argMax(rPrefill, axis: -1).asArray(Int32.self))
            #expect(argMax(qDecode, axis: -1).asArray(Int32.self) == argMax(rDecode, axis: -1).asArray(Int32.self))
            rateDiffs[bits] = maxAbsDiff(qPrefill, baseLogits)
        }
        #expect((rateDiffs[4] ?? 99) < (rateDiffs[3] ?? 0) && (rateDiffs[3] ?? 99) < (rateDiffs[2] ?? 0))
    }
}

extension LAMQNestedMultiRateWeightsTests {
    private func weightedHessianError(
        x: MLXArray,
        hessian: MLXArray,
        tables: MLXArray,
        indices: MLXArray,
        weights: [Double]
    ) -> Double {
        var total = 0.0
        for r in 0 ..< weights.count {
            total += weights[r] * rateHessianError(x: x, hessian: hessian, tableRow: tables[r], indices: indices)
        }
        return total
    }

    private func rateHessianError(
        x: MLXArray,
        hessian: MLXArray,
        tableRow: MLXArray,
        indices: MLXArray
    ) -> Double {
        Device.withDefaultDevice(.cpu) {
            let q = tableRow.take(indices.asType(.int32).reshaped([-1])).reshaped(x.shape).asType(.float64)
            let diff = x.asType(.float64) - q
            let quad = matmul(matmul(diff, hessian.asType(.float64)), diff.T)
            let tr = sum(quad.diagonal())
            eval(tr)
            return tr.item(Double.self)
        }
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    private func swapLinears(
        in model: Module,
        transform: (String, Linear) throws -> Module
    ) throws {
        var replacements: [(String, Module)] = []
        for (path, module) in model.leafModules().flattened() {
            if let linear = module as? Linear, type(of: module) == Linear.self {
                replacements.append((path, try transform(path, linear)))
            }
        }
        model.update(modules: ModuleChildren.unflattened(replacements))
        model.invalidateCompiledTraces()
    }
}

@Suite("LAMQ Nested Multi-Rate Converter & #546 Parity (#1404, #546)", .serialized)
struct LAMQNestedConverterParityTests {
    @Test("QuantizationTarget parses, validates, and round-trips lamq:nested4")
    func targetParseAndRoundTrip() throws {
        let parsed = try QuantizationTarget.parse(" LAMQ:NESTED4 ")
        #expect(parsed == .lamqNested4)
        #expect(parsed.specString == "lamq:nested4")
        #expect(parsed.suggestedTag == "LAMQ-Nested4")
        #expect(parsed.isLAMQ && !parsed.isDense && !parsed.supportsPVTune && !parsed.supportsQAT)
        #expect(!parsed.supportsZeroDequant)
        #expect(QuantizationTarget.standardCatalogSpecs.contains("lamq:nested4"))
        #expect(abs(parsed.effectiveBitsPerWeight - 4.08) < 1e-6)
        let encoded = try JSONEncoder().encode(parsed)
        let decoded = try JSONDecoder().decode(QuantizationTarget.self, from: encoded)
        #expect(decoded == .lamqNested4)
    }

    @Test("CLI, REST, Reducer, and Localization parity for lamq:nested4")
    func cliRestReducerAndLocalizationParity() async throws {
        let cmd = try ConvertSubcommand.parse(["/tmp/src", "--to", "lamq:nested4", "--out", "/tmp/out"])
        #expect(cmd.to == "lamq:nested4")

        var state = LibraryState()
        let model = LibraryModel(id: "Qwen/Qwen3-4B-BF16", sizeBytes: 8_000_000_000, isLoaded: false)
        _ = LibraryReducer.reduce(&state, .openConvert(model))
        var draft = try #require(state.convertDraft)
        draft.family = .lamqNested4
        draft.refreshSuggestedOutputId()
        _ = LibraryReducer.reduce(&state, .updateConvertDraft(draft))
        #expect(state.convertDraft?.resolvedTarget == .lamqNested4)
        #expect(state.convertDraft?.outputId.contains("LAMQ-Nested4") == true)

        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine)
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/convert/plan?source=org/model&target=lamq:nested4",
                method: .get
            ) { res in
                #expect(res.status == .ok)
                let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                #expect(plan.target == "lamq:nested4" && plan.supportedTargets.contains("lamq:nested4"))
            }
            let body = Data("""
            {"source":"org/model","output_id":"local/model-nested4","target":"lamq:nested4","stream":false}
            """.utf8)
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: body)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(ModelConversionResult.self, from: Data(res.body.readableBytesView))
                #expect(decoded.outputId == "local/model-nested4")
            }
        }

        let repoRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let en = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        #expect(Set(en.keys) == Set(ru.keys))
        for key in ["LAMQ Nested (nested4)", "Nested 4→3→2 bpw Gaussian compander with O(1) bit-plane truncation."] {
            #expect(en[key] != nil && ru[key] != nil)
        }
    }

    @Test("End-to-end synthetic BF16 -> lamq:nested4 -> BF16 universal convert round-trip")
    func endToEndNestedConvertRoundTrip() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "lamq-e2e-nested4-\(UUID().uuidString)")
        let srcDir = root.appending(component: "dense-src")
        let nestedDir = root.appending(component: "lamq-nested4")
        let backDir = root.appending(component: "back-bf16")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let tiny = try TinyModel.make(.qwen3Small)
        let origWeights = Dictionary(uniqueKeysWithValues: tiny.parameters().flattened())
        try save(arrays: origWeights, url: srcDir.appending(component: "model.safetensors"))
        var cfg = try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as! [String: Any]
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: srcDir.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: srcDir.appending(component: "tokenizer_config.json"))

        let req = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-nested4", target: .lamqNested4, stream: false)
        let res = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: srcDir, outputURL: nestedDir) { _ in }
        #expect(res.shards >= 1 && res.bytesAfter > 0 && res.bytesAfter < res.bytesBefore)

        let det = try UniversalSourceReader.detect(at: nestedDir)
        #expect(det.format == "lamq:nested4" && det.requiresCanonicalDecode && det.effectiveBPW > 3.5 && det.effectiveBPW < 4.5)

        let manifest = try JSONDecoder().decode(LAMQPackedManifest.self, from: Data(contentsOf: nestedDir.appending(component: "lamq.json")))
        #expect(manifest.target == "lamq:nested4" && manifest.method == "nested4" && manifest.bits == 4)
        #expect(!manifest.layers.isEmpty)

        let backReq = ModelConversionRequest(source: nestedDir.path, outputId: "local/tiny-nested4-bf16", target: .denseBF16, stream: false)
        let backRes = try await UniversalModelConverter.convertToDirectory(request: backReq, sourceURL: nestedDir, outputURL: backDir) { _ in }
        #expect(backRes.shards >= 1 && backRes.bytesAfter > 0)

        let backWeights = try loadArrays(url: backDir.appending(component: "model.safetensors"))
        #expect(Set(backWeights.keys) == Set(origWeights.keys))
        for (key, orig) in origWeights {
            let rec = try #require(backWeights[key])
            #expect(rec.shape == orig.shape && rec.dtype == .bfloat16)
            let diffNorm = sqrt(sum(square(orig.asType(.float32) - rec.asType(.float32))))
            let origNorm = sqrt(sum(square(orig.asType(.float32))))
            eval(diffNorm, origNorm)
            let relErr = Double(diffNorm.item(Float.self)) / max(1e-8, Double(origNorm.item(Float.self)))
            #expect(relErr.isFinite && relErr < 0.25, "\(key) relErr=\(relErr)")
        }
    }
}
