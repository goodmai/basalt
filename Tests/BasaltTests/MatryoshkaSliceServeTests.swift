import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Matryoshka slice-serve policy validation and savings math (#1594)")
struct MatryoshkaSliceServePolicyTests {
    @Test("Evaluates identity, dense, and affine-quantized slices with exact parameter reduction, byte savings, and speedup")
    func evaluatesValidDenseAndQuantizedSlicesWithExactMath() throws {
        let denseGeometry = MatryoshkaModelGeometry {
            $0.numHiddenLayers = 4; $0.hiddenSize = 128; $0.intermediateSize = 256
            $0.numAttentionHeads = 8; $0.numKeyValueHeads = 4; $0.headDim = 16
            $0.vocabSize = 512; $0.tieWordEmbeddings = false; $0.quantization = .denseBF16
        }

        let identity = try MatryoshkaSliceServePolicy.plan(request: MatryoshkaSliceRequest(), against: denseGeometry)
        #expect(identity.keptLayers == [0, 1, 2, 3] && identity.isContiguousLayerPrefix)
        #expect(identity.parameterReductionPercent == 0.0 && identity.memorySavingsBytes == 0)
        #expect(identity.kvCacheReductionPercent == 0.0 && identity.projectedDecodeSpeedup == 1.0)

        let req = MatryoshkaSliceRequest(
            mlpWidthRatio: 0.5, keptLayers: [0, 2], kvHeadRatio: 0.5, hiddenDimSlice: 64, attentionHeadRatio: 0.5
        )
        let plan = try MatryoshkaSliceServePolicy.plan(request: req, against: denseGeometry)
        #expect(plan.keptLayers == [0, 2] && !plan.isContiguousLayerPrefix)
        #expect(plan.slicedHiddenSize == 64 && plan.slicedIntermediateSize == 128)
        #expect(plan.slicedAttentionHeads == 4 && plan.slicedKeyValueHeads == 2)
        #expect(plan.kvCacheReductionPercent == 75.0)

        let fullLayerParams: UInt64 = 2 * 128 * (128 + 64) + 3 * 128 * 256 + 2 * 128
        let expectedFullParams: UInt64 = 4 * fullLayerParams + 2 * 512 * 128 + 128
        let slicedLayerParams: UInt64 = 2 * 64 * (64 + 32) + 3 * 64 * 128 + 2 * 64
        let expectedSlicedParams: UInt64 = 2 * slicedLayerParams + 2 * 512 * 64 + 64
        #expect(plan.fullParameterCount == expectedFullParams && plan.slicedParameterCount == expectedSlicedParams)
        #expect(plan.fullWeightBytes == expectedFullParams * 2 && plan.slicedWeightBytes == expectedSlicedParams * 2)
        #expect(plan.memorySavingsBytes == (expectedFullParams - expectedSlicedParams) * 2)
        let expectedPct = Double(expectedFullParams - expectedSlicedParams) / Double(expectedFullParams) * 100.0
        #expect(Swift.abs(plan.parameterReductionPercent - expectedPct) < 1e-9 && plan.projectedDecodeSpeedup > 1.0)

        let decoded = try JSONDecoder().decode(MatryoshkaSliceServePlan.self, from: try JSONEncoder().encode(plan))
        #expect(decoded == plan)
    }

    @Test("Affine-quantized slice accounting is exact and strictly monotonic across shrinking slices")
    func affineQuantizedSavingsAndMonotonicity() throws {
        let q4Geometry = MatryoshkaModelGeometry {
            $0.numHiddenLayers = 4; $0.hiddenSize = 256; $0.intermediateSize = 512
            $0.numAttentionHeads = 8; $0.numKeyValueHeads = 4; $0.headDim = 32
            $0.vocabSize = 1024; $0.tieWordEmbeddings = true; $0.quantization = .affine(bits: 4, groupSize: 64)
        }
        let full = try MatryoshkaSliceServePolicy.plan(request: MatryoshkaSliceRequest(), against: q4Geometry)
        let medium = try MatryoshkaSliceServePolicy.plan(
            request: MatryoshkaSliceRequest(mlpWidthRatio: 0.5, keptLayers: [0, 1, 2], kvHeadRatio: 0.5, hiddenDimSlice: 128),
            against: q4Geometry
        )
        let small = try MatryoshkaSliceServePolicy.plan(
            request: MatryoshkaSliceRequest(mlpWidthRatio: 0.25, keptLayers: [0, 2], kvHeadRatio: 0.25, hiddenDimSlice: 128, attentionHeadRatio: 0.5),
            against: q4Geometry
        )
        #expect(full.slicedWeightBytes > medium.slicedWeightBytes && medium.slicedWeightBytes > small.slicedWeightBytes)
        #expect(small.memorySavingsBytes > medium.memorySavingsBytes)
        #expect(small.parameterReductionPercent > medium.parameterReductionPercent)
        #expect(small.projectedDecodeSpeedup > medium.projectedDecodeSpeedup && medium.projectedDecodeSpeedup > 1.0)
        #expect(small.slicedIntermediateSize == 128 && small.slicedKeyValueHeads == 1)
    }

    @Test("Rejects unaligned groupSize slices, invalid GQA head ratios, empty or unordered layers, and bad ratios")
    func rejectsUnalignedAndUnsafeSliceRequests() throws {
        let q64 = MatryoshkaModelGeometry {
            $0.numHiddenLayers = 4; $0.hiddenSize = 128; $0.intermediateSize = 128
            $0.numAttentionHeads = 8; $0.numKeyValueHeads = 4; $0.headDim = 16
            $0.vocabSize = 256; $0.quantization = .affine(bits: 4, groupSize: 64)
        }
        let invalidRequests: [MatryoshkaSliceRequest] = [
            MatryoshkaSliceRequest(mlpWidthRatio: 0.25), MatryoshkaSliceRequest(mlpWidthRatio: 0.0),
            MatryoshkaSliceRequest(mlpWidthRatio: -0.5), MatryoshkaSliceRequest(mlpWidthRatio: 1.5),
            MatryoshkaSliceRequest(mlpWidthRatio: .nan), MatryoshkaSliceRequest(mlpWidthRatio: 0.3),
            MatryoshkaSliceRequest(keptLayers: []), MatryoshkaSliceRequest(keptLayers: [-1]),
            MatryoshkaSliceRequest(keptLayers: [4]), MatryoshkaSliceRequest(keptLayers: [0, 0]),
            MatryoshkaSliceRequest(keptLayers: [2, 1]), MatryoshkaSliceRequest(kvHeadRatio: 0.0),
            MatryoshkaSliceRequest(kvHeadRatio: 0.3), MatryoshkaSliceRequest(kvHeadRatio: 1.25),
            MatryoshkaSliceRequest(hiddenDimSlice: 0), MatryoshkaSliceRequest(hiddenDimSlice: 48),
            MatryoshkaSliceRequest(hiddenDimSlice: 256), MatryoshkaSliceRequest(attentionHeadRatio: 0.25),
        ]
        for bad in invalidRequests {
            #expect(throws: BasaltError.self) { _ = try MatryoshkaSliceServePolicy.plan(request: bad, against: q64) }
        }

        let badGQA = MatryoshkaModelGeometry { $0.numAttentionHeads = 6; $0.numKeyValueHeads = 4; $0.headDim = 16 }
        #expect(throws: BasaltError.self) { _ = try MatryoshkaSliceServePolicy.plan(request: MatryoshkaSliceRequest(), against: badGQA) }

        let mha6 = MatryoshkaModelGeometry { $0.numAttentionHeads = 6; $0.numKeyValueHeads = 6; $0.headDim = 16 }
        #expect(throws: BasaltError.self) {
            _ = try MatryoshkaSliceServePolicy.plan(request: MatryoshkaSliceRequest(kvHeadRatio: 2.0 / 3.0), against: mha6)
        }

        let strict = MatryoshkaSliceServePolicy(allowNonContiguousLayers: false, minMLPWidthRatio: 0.5, minKVHeadRatio: 0.5, minKeptLayerRatio: 0.5)
        #expect(throws: BasaltError.self) { _ = try strict.evaluate(request: MatryoshkaSliceRequest(keptLayers: [0, 2]), against: q64) }
        #expect(throws: BasaltError.self) { _ = try strict.evaluate(request: MatryoshkaSliceRequest(keptLayers: [0]), against: q64) }
        #expect(throws: BasaltError.self) { _ = try strict.evaluate(request: MatryoshkaSliceRequest(kvHeadRatio: 0.25), against: q64) }
    }
}

@Suite("Matryoshka slice exporter tensor parity and checkpoint reload (#1594)", .serialized)
struct MatryoshkaSliceExporterTests {
    @Test(
        "Dense and affine quantized tensor slices match reference matmul and MLX.quantizedMM bit-for-bit",
        arguments: [(4, 32), (4, 64), (8, 32)]
    )
    func denseAndAffineQuantizedTensorParity(quant: (Int, Int)) throws {
        let (bits, groupSize) = quant
        let (denseW, denseBias, x, gateW, upW, downW) = withRandomState(MLXRandom.RandomState(seed: UInt64(15940 + bits * 100 + groupSize))) {
            let w = MLXRandom.normal([128, 128], dtype: .float32) * 0.1
            let b = MLXRandom.normal([128], dtype: .float32) * 0.05
            let inp = MLXRandom.normal([1, 4, 64], dtype: .float32)
            let gw = MLXRandom.normal([128, 128], dtype: .float32) * 0.1
            let uw = MLXRandom.normal([128, 128], dtype: .float32) * 0.1
            let dw = MLXRandom.normal([128, 128], dtype: .float32) * 0.1
            eval(w, b, inp, gw, uw, dw)
            return (w, b, inp, gw, uw, dw)
        }
        let slicedDense = try MatryoshkaSliceExporter.sliceDenseTensor(denseW, outWidth: 96, inWidth: 64)
        #expect(slicedDense.shape == [96, 64])
        let denseActual = MLX.matmul(x, slicedDense.T)
        let denseRef = MLX.matmul(x, denseW[0 ..< 96, 0 ..< 64].T)
        eval(denseActual, denseRef)
        #expect(MLX.abs(denseActual - denseRef).max().item(Float.self) == 0.0)

        try verifyAffineLinearParity(denseW: denseW, denseBias: denseBias, input: x, bits: bits, groupSize: groupSize)
        try verifyQuantizedSwiGLUParity(gateW: gateW, upW: upW, downW: downW, input: x, bits: bits, groupSize: groupSize)
    }

    @Test("Exports dense checkpoint with contiguous and non-contiguous layers, rewrites config/index/manifest, and reloads with exact parity")
    func endToEndDenseCheckpointExportAndReload() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "matryoshka-export-dense-\(UUID().uuidString)")
        let srcDir = tmp.appending(component: "parent")
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let parent = try Self.writeDenseMatFormerFixture(to: srcDir)
        let prompt = MLXArray([Int32(2), 7, 15, 31]).reshaped(1, 4)

        let prefixDst = tmp.appending(component: "child_prefix")
        let prefixReq = MatryoshkaSliceRequest(mlpWidthRatio: 0.5, keptLayers: [0, 1], kvHeadRatio: 0.5, hiddenDimSlice: 32, attentionHeadRatio: 0.5)
        let prefixResult = try MatryoshkaSliceExporter.export(from: srcDir, to: prefixDst, request: prefixReq)
        try Self.verifyExportedArtifacts(at: prefixDst, expectedLayers: [0, 1], result: prefixResult)
        #expect(fm.fileExists(atPath: prefixDst.appending(component: "tokenizer.json").path))

        let child = try MatFormerModel(configurationData: try Data(contentsOf: prefixDst.appending(component: "config.json")))
        let loaded = try MLX.loadArrays(url: prefixDst.appending(component: "model.safetensors"))
        try child.update(parameters: ModuleParameters.unflattened(loaded), verify: [.all])
        let parentLogits = try parent.forward(prompt, slice: prefixResult.manifest.plan.sliceSpec, cache: nil).asType(.float32)
        let childLogits = try child.forward(prompt, granularity: .extraLarge, cache: nil).asType(.float32)
        eval(parentLogits, childLogits)
        #expect(MLX.abs(parentLogits - childLogits).max().item(Float.self) < 1e-5)
        #expect(MLX.argMax(parentLogits, axis: -1).asArray(Int32.self) == MLX.argMax(childLogits, axis: -1).asArray(Int32.self))

        let subsetDst = tmp.appending(component: "child_subset")
        let subsetResult = try MatryoshkaSliceExporter.export(
            from: srcDir, to: subsetDst, request: MatryoshkaSliceRequest(mlpWidthRatio: 0.5, keptLayers: [0, 2])
        )
        #expect(subsetResult.manifest.layerIndexMap == ["0": 0, "2": 1])
        let subsetWeights = try MLX.loadArrays(url: subsetDst.appending(component: "model.safetensors"))
        let parentWeights = Dictionary(uniqueKeysWithValues: parent.parameters().flattened())
        let expectedGate = try #require(parentWeights["model.layers.2.mlp.gate_proj.weight"])[0 ..< 64, 0 ..< 64]
        let actualGate = try #require(subsetWeights["model.layers.1.mlp.gate_proj.weight"])
        eval(expectedGate, actualGate)
        #expect(MLX.abs(expectedGate - actualGate).max().item(Float.self) == 0.0)

        let subsetModel = try MatFormerModel(configurationData: try Data(contentsOf: subsetDst.appending(component: "config.json")))
        try subsetModel.update(parameters: ModuleParameters.unflattened(subsetWeights), verify: [.all])
        let subsetOut = try subsetModel.forward(prompt, granularity: .extraLarge, cache: nil).asType(.float32)
        eval(subsetOut)
        #expect(subsetOut.shape == [1, 4, 64] && MLX.isFinite(subsetOut).all().item(Bool.self))
    }
}

extension MatryoshkaSliceExporterTests {
    @Test("Exports 4-bit affine quantized checkpoint with remapped layer overrides and reloads through normal quantized loader")
    func endToEndQuantizedCheckpointExportAndReload() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "matryoshka-export-q4-\(UUID().uuidString)")
        let srcDir = tmp.appending(component: "parent_q4")
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let parent = try Self.writeQuantizedMatFormerFixture(to: srcDir)
        let prompt = MLXArray([Int32(3), 11, 21, 39]).reshaped(1, 4)

        let prefixDst = tmp.appending(component: "child_q4_prefix")
        let prefixReq = MatryoshkaSliceRequest(mlpWidthRatio: 0.5, keptLayers: [0, 1], kvHeadRatio: 0.5, hiddenDimSlice: 32, attentionHeadRatio: 0.5)
        let prefixRes = try MatryoshkaSliceExporter.export(from: srcDir, to: prefixDst, request: prefixReq)
        try Self.verifyExportedArtifacts(at: prefixDst, expectedLayers: [0, 1], result: prefixRes)

        let prefixCfgData = try Data(contentsOf: prefixDst.appending(component: "config.json"))
        let prefixBase = try JSONDecoder().decode(BaseConfiguration.self, from: prefixCfgData)
        let prefixChild = try MatFormerModel(configurationData: prefixCfgData)
        try loadWeights(modelDirectory: prefixDst, model: prefixChild, perLayerQuantization: prefixBase.perLayerQuantization)
        let parentLogits = try parent.forward(prompt, slice: prefixRes.manifest.plan.sliceSpec, cache: nil).asType(.float32)
        let childLogits = try prefixChild.forward(prompt, granularity: .extraLarge, cache: nil).asType(.float32)
        eval(parentLogits, childLogits)
        #expect(MLX.abs(parentLogits - childLogits).max().item(Float.self) < 1e-4)
        #expect(MLX.argMax(parentLogits, axis: -1).asArray(Int32.self) == MLX.argMax(childLogits, axis: -1).asArray(Int32.self))

        let subsetDst = tmp.appending(component: "child_q4_subset")
        let subsetReq = MatryoshkaSliceRequest(mlpWidthRatio: 0.5, keptLayers: [0, 2], kvHeadRatio: 0.5, hiddenDimSlice: 32, attentionHeadRatio: 0.5)
        let subsetRes = try MatryoshkaSliceExporter.export(from: srcDir, to: subsetDst, request: subsetReq)
        #expect(subsetRes.manifest.layerIndexMap == ["0": 0, "2": 1])
        let subsetCfgData = try Data(contentsOf: subsetDst.appending(component: "config.json"))
        let subsetRaw = try #require(JSONSerialization.jsonObject(with: subsetCfgData) as? [String: Any])
        let subsetQuant = try #require(subsetRaw["quantization"] as? [String: Any])
        #expect(subsetQuant["model.layers.0.mlp.gate_proj"] != nil && subsetQuant["model.layers.1.mlp.gate_proj"] != nil)
        #expect(subsetQuant["model.layers.2.mlp.gate_proj"] == nil)

        let subsetBase = try JSONDecoder().decode(BaseConfiguration.self, from: subsetCfgData)
        let subsetChild = try MatFormerModel(configurationData: subsetCfgData)
        try loadWeights(modelDirectory: subsetDst, model: subsetChild, perLayerQuantization: subsetBase.perLayerQuantization)
        let subsetLogits = try subsetChild.forward(prompt, granularity: .extraLarge, cache: nil).asType(.float32)
        eval(subsetLogits)
        #expect(subsetLogits.shape == [1, 4, 128] && MLX.isFinite(subsetLogits).all().item(Bool.self))
    }

    @Test("Exporter rejects external symlink escape, existing destination, source alias, and unaligned quantized slices cleanly")
    func exporterSecurityAndRollbackGuards() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "matryoshka-export-guards-\(UUID().uuidString)")
        let (srcDir, existingDir, symlinkSrc) = (tmp.appending(component: "parent_q4"), tmp.appending(component: "existing"), tmp.appending(component: "symlink_escape"))
        for dir in [srcDir, existingDir, symlinkSrc] { try fm.createDirectory(at: dir, withIntermediateDirectories: true) }
        defer { try? fm.removeItem(at: tmp) }

        _ = try Self.writeQuantizedMatFormerFixture(to: srcDir)
        let marker = existingDir.appending(component: "keep.txt")
        try Data("intact".utf8).write(to: marker)
        let origConfig = try Data(contentsOf: srcDir.appending(component: "config.json"))

        #expect(throws: BasaltError.self) { _ = try MatryoshkaSliceExporter.export(from: srcDir, to: srcDir, request: MatryoshkaSliceRequest(mlpWidthRatio: 0.5)) }
        #expect(throws: BasaltError.self) { _ = try MatryoshkaSliceExporter.export(from: srcDir, to: existingDir, request: MatryoshkaSliceRequest(mlpWidthRatio: 0.5)) }
        #expect(try Data(contentsOf: marker) == Data("intact".utf8))
        #expect(try Data(contentsOf: srcDir.appending(component: "config.json")) == origConfig)

        let unalignedDst = tmp.appending(component: "unaligned_child")
        #expect(throws: BasaltError.self) { _ = try MatryoshkaSliceExporter.export(from: srcDir, to: unalignedDst, request: MatryoshkaSliceRequest(mlpWidthRatio: 0.125)) }
        #expect(!fm.fileExists(atPath: unalignedDst.path))

        try fm.createSymbolicLink(at: symlinkSrc.appending(component: "config.json"), withDestinationURL: srcDir.appending(component: "config.json"))
        try fm.copyItem(at: srcDir.appending(component: "model.safetensors"), to: symlinkSrc.appending(component: "model.safetensors"))
        let escapedDst = tmp.appending(component: "escaped_child")
        #expect(throws: BasaltError.self) { _ = try MatryoshkaSliceExporter.export(from: symlinkSrc, to: escapedDst, request: MatryoshkaSliceRequest(mlpWidthRatio: 0.5)) }
        #expect(!fm.fileExists(atPath: escapedDst.path))
        #expect(try fm.contentsOfDirectory(atPath: tmp.path).filter { $0.contains(".staging-") }.isEmpty)
    }
}

private extension MatryoshkaSliceExporterTests {
    func verifyAffineLinearParity(denseW: MLXArray, denseBias: MLXArray, input: MLXArray, bits: Int, groupSize: Int) throws {
        let (wq, scales, rawBiases) = MLX.quantized(denseW, groupSize: groupSize, bits: bits, mode: .affine)
        let biases = try #require(rawBiases)
        eval(wq, scales, biases)
        let full = MatryoshkaAffineLinearTensors(weight: wq, scales: scales, biases: biases, bias: denseBias, bits: bits, groupSize: groupSize)
        let sliced = try MatryoshkaSliceExporter.sliceAffineQuantizedLinear(full, outWidth: 96, inWidth: 64)
        let (packedIn, groups) = ((64 * bits) / 32, 64 / groupSize)
        #expect(sliced.weight.shape == [96, packedIn] && sliced.scales.shape == [96, groups] && sliced.biases.shape == [96, groups])
        #expect(sliced.bias?.shape == [96] && sliced.weight.dtype == .uint32 && sliced.scales.dtype == scales.dtype && sliced.biases.dtype == biases.dtype)

        let actualQMM = MLX.quantizedMM(
            input, sliced.weight, scales: sliced.scales, biases: sliced.biases, transpose: true, groupSize: groupSize, bits: bits, mode: .affine
        ) + (try #require(sliced.bias))
        let refQMM = MLX.quantizedMM(
            input, wq[0 ..< 96, 0 ..< packedIn], scales: scales[0 ..< 96, 0 ..< groups], biases: biases[0 ..< 96, 0 ..< groups],
            transpose: true, groupSize: groupSize, bits: bits, mode: .affine
        ) + denseBias[0 ..< 96]
        let deq = MLX.dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: bits, mode: .affine, dtype: .float32)
        let refDense = MLX.matmul(input, deq[0 ..< 96, 0 ..< 64].T) + denseBias[0 ..< 96]
        eval(actualQMM, refQMM, refDense)
        #expect(MLX.abs(actualQMM - refQMM).max().item(Float.self) == 0.0)
        #expect(MLX.abs(actualQMM - refDense).max().item(Float.self) < 1e-4)
        #expect(throws: BasaltError.self) { _ = try MatryoshkaSliceExporter.sliceAffineQuantizedLinear(full, outWidth: 96, inWidth: 48) }
        #expect(throws: BasaltError.self) { _ = try MatryoshkaSliceExporter.sliceDenseTensor(wq, outWidth: 96, inWidth: packedIn) }
    }

    func verifyQuantizedSwiGLUParity(gateW: MLXArray, upW: MLXArray, downW: MLXArray, input: MLXArray, bits: Int, groupSize: Int) throws {
        let (gq, gs, gbRaw) = MLX.quantized(gateW, groupSize: groupSize, bits: bits, mode: .affine)
        let (uq, us, ubRaw) = MLX.quantized(upW, groupSize: groupSize, bits: bits, mode: .affine)
        let (dq, ds, dbRaw) = MLX.quantized(downW, groupSize: groupSize, bits: bits, mode: .affine)
        let (gb, ub, db) = (try #require(gbRaw), try #require(ubRaw), try #require(dbRaw))
        let sg = try MatryoshkaSliceExporter.sliceAffineQuantizedLinear(
            MatryoshkaAffineLinearTensors(weight: gq, scales: gs, biases: gb, bits: bits, groupSize: groupSize), outWidth: 64, inWidth: 64
        )
        let su = try MatryoshkaSliceExporter.sliceAffineQuantizedLinear(
            MatryoshkaAffineLinearTensors(weight: uq, scales: us, biases: ub, bits: bits, groupSize: groupSize), outWidth: 64, inWidth: 64
        )
        let sd = try MatryoshkaSliceExporter.sliceAffineQuantizedLinear(
            MatryoshkaAffineLinearTensors(weight: dq, scales: ds, biases: db, bits: bits, groupSize: groupSize), outWidth: 64, inWidth: 64
        )
        let gateOut = MLXNN.silu(MLX.quantizedMM(input, sg.weight, scales: sg.scales, biases: sg.biases, transpose: true, groupSize: groupSize, bits: bits, mode: .affine))
        let upOut = MLX.quantizedMM(input, su.weight, scales: su.scales, biases: su.biases, transpose: true, groupSize: groupSize, bits: bits, mode: .affine)
        let actualMLP = MLX.quantizedMM(gateOut * upOut, sd.weight, scales: sd.scales, biases: sd.biases, transpose: true, groupSize: groupSize, bits: bits, mode: .affine)
        let gDeq = MLX.dequantized(gq, scales: gs, biases: gb, groupSize: groupSize, bits: bits, mode: .affine, dtype: .float32)[0 ..< 64, 0 ..< 64]
        let uDeq = MLX.dequantized(uq, scales: us, biases: ub, groupSize: groupSize, bits: bits, mode: .affine, dtype: .float32)[0 ..< 64, 0 ..< 64]
        let dDeq = MLX.dequantized(dq, scales: ds, biases: db, groupSize: groupSize, bits: bits, mode: .affine, dtype: .float32)[0 ..< 64, 0 ..< 64]
        let refMLP = MLX.matmul(MLXNN.silu(MLX.matmul(input, gDeq.T)) * MLX.matmul(input, uDeq.T), dDeq.T)
        eval(actualMLP, refMLP)
        #expect(MLX.abs(actualMLP - refMLP).max().item(Float.self) < 1e-3)
    }

    static func writeDenseMatFormerFixture(to dir: URL) throws -> MatFormerModel {
        let cfg = MatFormerConfiguration {
            $0.hiddenSize = 64; $0.numHiddenLayers = 4; $0.intermediateSize = 128
            $0.numAttentionHeads = 4; $0.numKeyValueHeads = 2; $0.headDim = 16
            $0.vocabSize = 64; $0.tieWordEmbeddings = false; $0.matformerFactors = [1.0, 0.5]
        }
        let model = withRandomState(MLXRandom.RandomState(seed: 159411)) { let m = MatFormerModel(cfg); eval(m); return m }
        try JSONEncoder().encode(cfg).write(to: dir.appending(component: "config.json"))
        try Data(#"{"version":"1.0"}"#.utf8).write(to: dir.appending(component: "tokenizer.json"))
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: dir.appending(component: "model.safetensors"))
        return model
    }

    static func writeQuantizedMatFormerFixture(to dir: URL) throws -> MatFormerModel {
        let cfg = MatFormerConfiguration {
            $0.hiddenSize = 64; $0.numHiddenLayers = 4; $0.intermediateSize = 128
            $0.numAttentionHeads = 4; $0.numKeyValueHeads = 2; $0.headDim = 16
            $0.vocabSize = 128; $0.tieWordEmbeddings = false
        }
        let model = withRandomState(MLXRandom.RandomState(seed: 159412)) {
            let m = MatFormerModel(cfg)
            eval(m)
            MLXNN.quantize(model: m) { path, module in
                guard module is Linear else { return nil }
                let bits = (path == "model.layers.0.mlp.gate_proj" || path == "model.layers.2.mlp.gate_proj") ? 8 : 4
                return (groupSize: 32, bits: bits, mode: .affine)
            }
            eval(m)
            return m
        }
        var raw = try #require(JSONSerialization.jsonObject(with: try JSONEncoder().encode(cfg)) as? [String: Any])
        raw["quantization"] = [
            "bits": 4, "group_size": 32, "mode": "affine",
            "model.layers.0.mlp.gate_proj": ["bits": 8, "group_size": 32, "mode": "affine"],
            "model.layers.2.mlp.gate_proj": ["bits": 8, "group_size": 32, "mode": "affine"],
        ] as [String: Any]
        try JSONSerialization.data(withJSONObject: raw, options: [.prettyPrinted, .sortedKeys]).write(to: dir.appending(component: "config.json"))
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: dir.appending(component: "model.safetensors"))
        return model
    }

    static func verifyExportedArtifacts(at dstDir: URL, expectedLayers: [Int], result: MatryoshkaSliceExportResult) throws {
        let indexManifest = try SafetensorsIndexResolver.resolve(in: dstDir)
        #expect(indexManifest.isIndexDriven)
        let loaded = try MLX.loadArrays(url: dstDir.appending(component: "model.safetensors"))
        #expect(Set(try #require(indexManifest.weightMap).keys) == Set(loaded.keys))

        let decodedManifest = try JSONDecoder().decode(
            MatryoshkaSliceManifest.self,
            from: try Data(contentsOf: dstDir.appending(component: MatryoshkaSliceManifest.fileName))
        )
        #expect(decodedManifest == result.manifest && decodedManifest.schemaVersion == MatryoshkaSliceManifest.currentSchemaVersion)
        #expect(decodedManifest.keptLayers == expectedLayers && decodedManifest.tensorCount == loaded.count)
        #expect(decodedManifest.shardFiles == ["model.safetensors"])
        #expect(decodedManifest.totalWeightBytes == loaded.values.reduce(UInt64(0)) { $0 + UInt64($1.nbytes) })
        #expect(decodedManifest.plan.parameterReductionPercent > 0.0 && decodedManifest.plan.projectedDecodeSpeedup > 1.0)
        #expect(decodedManifest.plan.memorySavingsBytes > 0)
    }
}

extension MatryoshkaSliceServePolicyTests {
    @Test("Rejects unrepresentable tensor dimensions and layer counts before constructing a slice")
    func rejectOversizedGeometry() throws {
        let tooWide = Int(Int32.max) + 1
        let geometries = [
            MatryoshkaModelGeometry { $0.intermediateSize = .max },
            MatryoshkaModelGeometry { $0.numHiddenLayers = .max },
            MatryoshkaModelGeometry { $0.hiddenSize = tooWide },
            MatryoshkaModelGeometry { $0.vocabSize = tooWide },
            MatryoshkaModelGeometry { $0.headDim = Int(Int32.max) },
            MatryoshkaModelGeometry {
                $0.numAttentionHeads = .max
                $0.numKeyValueHeads = .max
                $0.headDim = 1
            },
        ]
        for geometry in geometries {
            let data = try JSONEncoder().encode(geometry)
            let decoded = try JSONDecoder().decode(MatryoshkaModelGeometry.self, from: data)
            #expect(throws: BasaltError.self) {
                try MatryoshkaSliceServePolicy.plan(request: MatryoshkaSliceRequest(), against: decoded)
            }
        }
    }

    @Test("Direct storage estimates validate quantization and normalize affine metadata")
    func directStorageBounds() throws {
        let upper = MatryoshkaQuantizationGeometry(groupSize: 64, bits: 4, mode: "AFFINE")
        #expect(try upper.linearStorageBytes(outDim: 16, inDim: 64) == 576)
        let bad = [
            MatryoshkaQuantizationGeometry(bits: -16),
            MatryoshkaQuantizationGeometry.affine(bits: -16, groupSize: 64),
            MatryoshkaQuantizationGeometry(groupSize: 64, bits: 4, mode: "unknown"),
            MatryoshkaQuantizationGeometry(groupSize: 64, bits: 4, mode: "mxfp4"),
        ]
        for format in bad {
            #expect(throws: BasaltError.self) { try format.linearStorageBytes(outDim: 16, inDim: 64) }
            #expect(throws: BasaltError.self) { try format.validateInputDimension(64, label: "test") }
        }
    }
}

extension MatryoshkaSliceExporterTests {
    @Test("Rejects an unrepresentable common group width before publishing a mixed checkpoint")
    func rejectOverflowingGroupLayout() throws {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appending(component: "matryoshka-groups-\(UUID().uuidString)")
        let parent = root.appending(component: "parent")
        let child = root.appending(component: "child")
        try manager.createDirectory(at: parent, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: root) }
        _ = try Self.writeQuantizedMatFormerFixture(to: parent)
        let url = parent.appending(component: "config.json")
        let data = try Data(contentsOf: url)
        var json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var quant = try #require(json["quantization"] as? [String: Any])
        for group in [Int.max, Int(Int32.max)] {
            quant["model.layers.0.mlp.gate_proj"] = ["bits": 8, "group_size": group, "mode": "affine"] as [String: Any]
            json["quantization"] = quant
            try JSONSerialization.data(withJSONObject: json).write(to: url)
            let failure = try #require(throws: BasaltError.self) {
                try MatryoshkaSliceExporter.export(from: parent, to: child, request: MatryoshkaSliceRequest())
            }
            guard case .modelConfigurationInvalid(_, let reason) = failure else {
                Issue.record("Expected an invalid quantization configuration")
                return
            }
            #expect(reason.contains("Combined quantization group width"))
            #expect(!manager.fileExists(atPath: child.path))
        }
    }
}
