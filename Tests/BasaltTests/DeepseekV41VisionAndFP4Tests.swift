@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

private struct FP4TestShape {
    let leading: Int
    let rows: Int
    let packedCols: Int
}

private enum DeepseekV41TestMath {
    static func scalarE2M1(_ nibble: UInt8) -> Float {
        let sign: Float = (nibble & 0x08) != 0 ? -1.0 : 1.0
        let exp = Int((nibble >> 1) & 0x03)
        let mant = Int(nibble & 0x01)
        if exp == 0 {
            return sign * (Float(mant) * 0.5)
        }
        return sign * scalbn(1.0 + Float(mant) * 0.5, exp - 1)
    }

    static func scalarUE8M0(_ byte: UInt8) -> Float {
        byte == 255 ? .nan : scalbn(1.0, Int(byte) - 127)
    }

    static func scalarDequantizeFP4(
        packed: [UInt8],
        scales: [Float],
        globalScales: [Float]?,
        shape: FP4TestShape,
        blockSize: Int
    ) -> [Float] {
        let unpackedCols = shape.packedCols * 2
        let scaleCols = (unpackedCols + blockSize - 1) / blockSize
        var out = [Float](repeating: 0, count: shape.leading * shape.rows * unpackedCols)
        for e in 0 ..< shape.leading {
            let gs: Float
            if let globalScales, !globalScales.isEmpty {
                gs = globalScales.count == 1 ? globalScales[0] : globalScales[e]
            } else {
                gs = 1.0
            }
            for r in 0 ..< shape.rows {
                for p in 0 ..< shape.packedCols {
                    let byte = packed[(e * shape.rows + r) * shape.packedCols + p]
                    let c0 = p * 2
                    let c1 = c0 + 1
                    let s0 = scales[(e * shape.rows + r) * scaleCols + (c0 / blockSize)]
                    let s1 = scales[(e * shape.rows + r) * scaleCols + (c1 / blockSize)]
                    let base = (e * shape.rows + r) * unpackedCols
                    out[base + c0] = scalarE2M1(byte & 0x0F) * s0 * gs
                    out[base + c1] = scalarE2M1((byte >> 4) & 0x0F) * s1 * gs
                }
            }
        }
        return out
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        return zip(lhs, rhs).map { abs($0 - $1) }.max() ?? 0
    }

    static func greedyTokens(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32).reshaped(-1)
        eval(ids)
        return ids.asArray(Int32.self)
    }

    static func makeSeededV41Model(json: String = DeepseekV4Model.tinyV41VisionConfigJSON, seed: UInt64 = 97411) throws -> DeepseekV4Model {
        try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try DeepseekV4Model(configurationData: Data(json.utf8))
            var updates: [(String, MLXArray)] = []
            for (name, arr) in model.parameters().flattened() {
                if name.hasSuffix(".mlp.gate.weight") || name.hasSuffix(".phi_weight") {
                    updates.append((name, MLXRandom.normal(arr.shape, dtype: arr.dtype) * Float(0.25)))
                } else if name.hasSuffix(".mlp.gate.e_score_correction_bias") {
                    updates.append((name, MLXRandom.uniform(low: -0.25, high: 0.25, arr.shape, dtype: arr.dtype)))
                } else if name.hasSuffix(".alpha_pre") || name.hasSuffix(".alpha_post") || name.hasSuffix(".alpha_res") {
                    updates.append((name, MLXArray([Float(0.2)]).asType(arr.dtype)))
                }
            }
            if !updates.isEmpty {
                try model.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys])
            }
            eval(model)
            return model
        }
    }

    static func syntheticPackedBytes(count: Int) -> [UInt8] {
        (0 ..< count).map { idx in
            let lo = UInt8((idx * 5 + 3) & 0x0F)
            let hi = UInt8((idx * 7 + 11) & 0x0F)
            return lo | (hi << 4)
        }
    }
}

private final class DeepseekV41RouteProbe: ForwardProbe {
    var topKIndices: [Int: [Int32]] = [:]

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func wantsAttention(layer: Int) -> Bool { false }
    func attentionWeights(layer: Int, _ probs: MLXArray) {}
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        let host = indices.asType(.int32).reshaped(-1)
        eval(host)
        topKIndices[layer] = host.asArray(Int32.self)
    }
}

@Suite("DeepSeek V4.1 FP4 E2M1/UE8M0/NVFP4 Expert Dequantization (#974, #228)", .serialized)
struct DeepseekV41FP4DequantTests {
    @Test("MXFP4 E2M1 + UE8M0 block-32 and block-16 dequantization matches scalar E2M1 LUT math within 1e-5")
    func mxfp4UE8M0MatchesScalarLUT() throws {
        for nib in UInt8(0) ..< 16 {
            #expect(DeepseekV41TestMath.scalarE2M1(nib) == DeepseekV4Checkpoint.fp4E2M1LUT[Int(nib)])
        }
        let packed3D = DeepseekV41TestMath.syntheticPackedBytes(count: 4 * 8 * 32)
        let ue8m03D = (0 ..< 4 * 8 * 2).map { UInt8(123 + ($0 % 9)) }
        let expected3D = DeepseekV41TestMath.scalarDequantizeFP4(
            packed: packed3D, scales: ue8m03D.map(DeepseekV41TestMath.scalarUE8M0),
            globalScales: nil, shape: FP4TestShape(leading: 4, rows: 8, packedCols: 32), blockSize: 32
        )
        let cfg = DeepseekV4Configuration { c in
            c.hiddenSize = 64; c.numHiddenLayers = 2; c.firstKDenseReplace = 1
            c.nRoutedExperts = 4; c.numExpertsPerTok = 2; c.moeIntermediateSize = 8
            c.numNextnPredictLayers = 0; c.expertDType = "mxfp4"
        }
        let sanitized = DeepseekV4Checkpoint.sanitize([
            "model.embed_tokens.weight": MLXArray.zeros([64, 64], dtype: .float32),
            "model.layers.1.mlp.switch_mlp.gate_proj.weight": MLXArray(packed3D, [4, 8, 32]),
            "model.layers.1.mlp.switch_mlp.gate_proj.weight_scale": MLXArray(ue8m03D, [4, 8, 2]),
            "model.layers.1.mlp.switch_mlp.up_proj.weight": MLXArray(packed3D, [4, 8, 32]),
            "model.layers.1.mlp.switch_mlp.up_proj.weight_scale_inv": MLXArray(ue8m03D, [4, 8, 2]),
            "model.layers.1.mlp.switch_mlp.down_proj.weight": MLXArray(packed3D, [4, 8, 32]),
            "model.layers.1.mlp.switch_mlp.down_proj.scales": MLXArray(ue8m03D, [4, 8, 2]),
        ], config: cfg)
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let decoded = try #require(sanitized["model.layers.1.mlp.switch_mlp.\(proj).weight"])
            eval(decoded)
            #expect(decoded.shape == [4, 8, 64] && decoded.dtype == .float32)
            #expect(DeepseekV41TestMath.maxAbsDiff(decoded.asArray(Float.self), expected3D) < 1e-5)
        }
        #expect(sanitized["model.layers.1.mlp.switch_mlp.gate_proj.weight_scale"] == nil)
        #expect(sanitized["model.layers.1.mlp.switch_mlp.up_proj.weight_scale_inv"] == nil)
        #expect(sanitized["model.layers.1.mlp.switch_mlp.down_proj.scales"] == nil)

        let packed2D = DeepseekV41TestMath.syntheticPackedBytes(count: 6 * 16)
        let ue8m02D = (0 ..< 6 * 2).map { UInt8(124 + ($0 % 7)) }
        let expected2D = DeepseekV41TestMath.scalarDequantizeFP4(
            packed: packed2D, scales: ue8m02D.map(DeepseekV41TestMath.scalarUE8M0),
            globalScales: nil, shape: FP4TestShape(leading: 1, rows: 6, packedCols: 16), blockSize: 16
        )
        let decoded2D = try DeepseekV4Checkpoint.dequantizeFP4BlockTensor(
            MLXArray(packed2D, [6, 16]), scales: MLXArray(ue8m02D, [6, 2]),
            scaleFormat: .ue8m0, blockSize: 16, dtype: .float32
        )
        eval(decoded2D)
        #expect(decoded2D.shape == [6, 32])
        #expect(DeepseekV41TestMath.maxAbsDiff(decoded2D.asArray(Float.self), expected2D) < 1e-5)
    }

    @Test("NVFP4 E2M1 + E4M3/float block-16 scales + scalar/per-expert global_scale matches scalar LUT within 1e-5")
    func nvfp4E4M3AndFloatGlobalScaleMatchesScalarLUT() throws {
        let packed3D = DeepseekV41TestMath.syntheticPackedBytes(count: 2 * 4 * 16)
        let e4m3Bytes = (0 ..< 2 * 4 * 2).map { UInt8(0x30 + ($0 % 24)) }
        let e4m3Floats = e4m3Bytes.map(HFExternalQuantImporter.e4m3Value(forByte:))
        let perExpertGS: [Float] = [0.75, 1.35]
        let expectedE4M3 = DeepseekV41TestMath.scalarDequantizeFP4(
            packed: packed3D,
            scales: e4m3Floats,
            globalScales: perExpertGS,
            shape: FP4TestShape(leading: 2, rows: 4, packedCols: 16),
            blockSize: 16
        )

        let floatScales = (0 ..< 4 * 2).map { Float(0.25) + Float($0) * Float(0.125) }
        let scalarGS: Float = 0.625
        let packed2D = Array(packed3D.prefix(4 * 16))
        let expectedFloat = DeepseekV41TestMath.scalarDequantizeFP4(
            packed: packed2D,
            scales: floatScales,
            globalScales: [scalarGS],
            shape: FP4TestShape(leading: 1, rows: 4, packedCols: 16),
            blockSize: 16
        )

        let cfg = DeepseekV4Configuration { c in
            c.hiddenSize = 32
            c.numHiddenLayers = 2
            c.firstKDenseReplace = 1
            c.nRoutedExperts = 2
            c.numExpertsPerTok = 1
            c.moeIntermediateSize = 2
            c.numNextnPredictLayers = 0
            c.expertDType = "nvfp4"
        }
        let sanitized = DeepseekV4Checkpoint.sanitize([
            "model.embed_tokens.weight": MLXArray.zeros([32, 32], dtype: .float32),
            "model.layers.1.mlp.experts.gate_up_proj.weight": MLXArray(packed3D, [2, 4, 16]),
            "model.layers.1.mlp.experts.gate_up_proj.weight_scale": MLXArray(e4m3Bytes, [2, 4, 2]),
            "model.layers.1.mlp.experts.gate_up_proj.global_scale": MLXArray(perExpertGS, [2]),
            "model.layers.0.mlp.gate_proj.weight": MLXArray(packed2D, [4, 16]),
            "model.layers.0.mlp.gate_proj.weight_scale": MLXArray(floatScales, [4, 2]),
            "model.layers.0.mlp.gate_proj.weight_scale_2": MLXArray(scalarGS),
        ], config: cfg)

        let gateSplit = try #require(sanitized["model.layers.1.mlp.switch_mlp.gate_proj.weight"])
        let upSplit = try #require(sanitized["model.layers.1.mlp.switch_mlp.up_proj.weight"])
        let denseNVFP4 = try #require(sanitized["model.layers.0.mlp.gate_proj.weight"])
        let recombined = concatenated([gateSplit, upSplit], axis: -2)
        eval(recombined, denseNVFP4)
        #expect(gateSplit.shape == [2, 2, 32] && upSplit.shape == [2, 2, 32])
        #expect(DeepseekV41TestMath.maxAbsDiff(recombined.asArray(Float.self), expectedE4M3) < 1e-5)
        #expect(DeepseekV41TestMath.maxAbsDiff(denseNVFP4.asArray(Float.self), expectedFloat) < 1e-5)
        #expect(sanitized["model.layers.1.mlp.experts.gate_up_proj.global_scale"] == nil)
        #expect(sanitized["model.layers.0.mlp.gate_proj.weight_scale_2"] == nil)
    }

    @Test("FP4 dequant respects compute dtypes (bf16/fp16/fp32) and leaves native uint32 MLX affine weights intact")
    func fp4TargetDTypesAndNativeQuantPreservation() throws {
        let packed = DeepseekV41TestMath.syntheticPackedBytes(count: 4 * 16)
        let ue8m0 = [UInt8](repeating: 127, count: 4)
        for (name, expectedDType) in [("bfloat16", DType.bfloat16), ("float16", DType.float16), ("float32", DType.float32)] {
            let cfg = DeepseekV4Configuration { c in
                c.numHiddenLayers = 1
                c.firstKDenseReplace = 1
                c.nRoutedExperts = 0
                c.numNextnPredictLayers = 0
                c.expertDType = name
            }
            let out = DeepseekV4Checkpoint.sanitize([
                "model.layers.0.mlp.gate_proj.weight": MLXArray(packed, [4, 16]),
                "model.layers.0.mlp.gate_proj.weight_scale": MLXArray(ue8m0, [4, 1]),
            ], config: cfg)
            let w = try #require(out["model.layers.0.mlp.gate_proj.weight"])
            #expect(w.dtype == expectedDType && w.shape == [4, 32])
        }

        let (wq, scales, biases) = MLX.quantized(MLXRandom.normal([8, 32], dtype: .float32), groupSize: 32, bits: 4)
        let cfg = DeepseekV4Configuration { c in
            c.numHiddenLayers = 1
            c.firstKDenseReplace = 1
            c.nRoutedExperts = 0
            c.numNextnPredictLayers = 0
        }
        var raw: [String: MLXArray] = [
            "model.layers.0.mlp.gate_proj.weight": wq,
            "model.layers.0.mlp.gate_proj.scales": scales,
        ]
        if let biases { raw["model.layers.0.mlp.gate_proj.biases"] = biases }
        let kept = DeepseekV4Checkpoint.sanitize(raw, config: cfg)
        #expect(kept["model.layers.0.mlp.gate_proj.weight"]?.dtype == .uint32)
        #expect(kept["model.layers.0.mlp.gate_proj.scales"] != nil)
    }
}

@Suite("DeepSeek V4.1 VLM Vision Tower & Prepare Splice Parity (#974, #228)", .serialized)
struct DeepseekV41VisionTowerAndPrepareTests {
    @Test("DeepseekV41VisionTower encodes NHWC/NCHW/dynamic grids and checkpoint sanitize preserves vision weights")
    func visionTowerShapesAndSanitizeRoundTrip() async throws {
        await DeepseekV4Model.registerAliases()
        let data = Data(DeepseekV4Model.tinyV41VisionConfigJSON.utf8)
        let vlmCreated = try await VLMTypeRegistry.shared.createModel(configuration: data, modelType: "deepseek_v41")
        #expect(vlmCreated is any VLMModel)
        let createdV41 = try #require(vlmCreated as? DeepseekV4Model)
        #expect(createdV41.visionTower != nil)

        let model = try DeepseekV41TestMath.makeSeededV41Model(seed: 97412)
        let nhwc = withRandomState(MLXRandom.RandomState(seed: 97413)) {
            MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.25)
        }
        let nchw = nhwc.transposed(0, 3, 1, 2)
        let outNHWC = try model.encodeVision(nhwc)
        let outNCHW = try model.encodeVision(nchw)
        let outDynamic = try model.encodeVision(MLXRandom.normal([1, 24, 16, 3], dtype: .float32) * Float(0.2))
        let outOddGrid = try model.encodeVision(MLXRandom.normal([1, 12, 12, 3], dtype: .float32) * Float(0.2))
        eval(outNHWC, outNCHW, outDynamic, outOddGrid)

        #expect(outNHWC.shape == [1, 4, 64] && all(isFinite(outNHWC)).item(Bool.self))
        #expect(DeepseekV41TestMath.maxAbsDiff(outNHWC, outNCHW) < 1e-5)
        #expect(outDynamic.shape == [1, 6, 64] && all(isFinite(outDynamic)).item(Bool.self))
        #expect(outOddGrid.shape == [1, 4, 64] && all(isFinite(outOddGrid)).item(Bool.self))

        var hfWeights: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            if key == "vision_tower.embeddings.patch_embedding.weight" {
                hfWeights["visual.embeddings.patch_embedding.weight"] = value.transposed(0, 3, 1, 2)
            } else if key.hasPrefix("vision_tower.projector.fc1.") {
                hfWeights["vision_projector.1." + key.dropFirst("vision_tower.projector.fc1.".count)] = value
            } else if key.hasPrefix("vision_tower.") {
                hfWeights["visual." + key.dropFirst("vision_tower.".count)] = value
            } else {
                hfWeights[key] = value
            }
        }
        hfWeights["visual.embeddings.position_ids"] = MLXArray(Int32(0) ..< Int32(16))

        let restored = try DeepseekV4Model(configurationData: data)
        let sanitized = restored.sanitize(weights: hfWeights)
        #expect(sanitized["vision_tower.embeddings.position_ids"] == nil)
        #expect(sanitized["vision_tower.projector.fc1.weight"] != nil)
        try restored.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(restored)
        let restoredVision = try restored.encodeVision(nhwc)
        eval(restoredVision)
        #expect(DeepseekV41TestMath.maxAbsDiff(outNHWC, restoredVision) <= 1e-4)
    }

    @Test("DeepseekV4Model VLM prepare splices vision embeddings and matches full forward across chunked and decoded steps")
    func vlmPrepareSpliceAndCachedForwardParity() throws {
        let model = try DeepseekV41TestMath.makeSeededV41Model(seed: 97414)
        let imgTok = Int32(model.configuration.resolvedImageTokenId)
        let img = withRandomState(MLXRandom.RandomState(seed: 97415)) {
            MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.2)
        }
        let visFeat = try model.encodeVision(img).reshaped(-1, model.configuration.hiddenSize)
        let promptTokens: [Int32] = [3, 17, imgTok, imgTok, imgTok, imgTok, 42, 9, 61]
        let ids = MLXArray(promptTokens)[.newAxis]
        let spliced = try model.spliceVisionEmbeddings(textIds: ids, imageEmbeddings: visFeat)
        eval(visFeat, spliced)

        #expect(DeepseekV41TestMath.maxAbsDiff(spliced[0, 2 ..< 6, 0...], visFeat) <= 1e-5)
        let refHidden = model.model.forwardHidden(spliced, tokenIDs: ids, cache: nil)
        let refTailLogits = model.projectLogits(refHidden[0..., (refHidden.dim(1) - 1)...])

        let lmInput = LMInput(text: LMInput.Text(tokens: ids), image: LMInput.ProcessedImage(pixels: img))
        let fullCache = try model.newCache(parameters: nil)
        let chunkCache = try model.newCache(parameters: nil)
        let fullPrep = try model.prepare(lmInput, cache: fullCache, windowSize: 64)
        let chunkPrep = try model.prepare(lmInput, cache: chunkCache, windowSize: 3)
        guard case .logits(let fullOut) = fullPrep, case .logits(let chunkOut) = chunkPrep else {
            Issue.record("Expected .logits prepare result for multimodal deepseek_v41 prompt")
            return
        }
        eval(refTailLogits, fullOut.logits, chunkOut.logits)
        #expect(DeepseekV41TestMath.greedyTokens(refTailLogits) == DeepseekV41TestMath.greedyTokens(fullOut.logits))
        #expect(DeepseekV41TestMath.greedyTokens(fullOut.logits) == DeepseekV41TestMath.greedyTokens(chunkOut.logits))
        #expect(DeepseekV41TestMath.maxAbsDiff(refTailLogits, fullOut.logits) <= 1e-3)
        #expect(DeepseekV41TestMath.maxAbsDiff(fullOut.logits, chunkOut.logits) <= 1e-3)

        var nextTok = DeepseekV41TestMath.greedyTokens(fullOut.logits)[0]
        for _ in 0 ..< 3 {
            let stepA = model(MLXArray([nextTok])[.newAxis], cache: fullCache)
            let stepB = model(MLXArray([nextTok])[.newAxis], cache: chunkCache)
            eval(stepA, stepB)
            let tokA = DeepseekV41TestMath.greedyTokens(stepA)[0]
            let tokB = DeepseekV41TestMath.greedyTokens(stepB)[0]
            #expect(tokA == tokB)
            #expect(DeepseekV41TestMath.maxAbsDiff(stepA, stepB) <= 1e-3)
            nextTok = tokA
        }

        let badIds = MLXArray([Int32(3), imgTok, imgTok, 9])[.newAxis]
        #expect(throws: BasaltError.self) {
            _ = try model.spliceVisionEmbeddings(textIds: badIds, imageEmbeddings: visFeat)
        }
    }
}

@Suite("DeepSeek V4.1 MTP, Hash Routing, Sinkhorn & ExpertStreaming Parity (#974, #228)", .serialized)
struct DeepseekV41MTPAndStreamingParityTests {
    @Test("DeepseekV4MTPPredictor, hash-routing, and Sinkhorn hyper-connections match reference parity")
    func mtpHashRoutingAndSinkhornParity() throws {
        let json = DeepseekV4Model.tinyV41VisionConfigJSON
            .replacingOccurrences(of: "\"num_hash_layers\": 1", with: "\"num_hash_layers\": 2")
        let model = try DeepseekV41TestMath.makeSeededV41Model(json: json, seed: 97416)
        let cfg = model.configuration
        let prompt = MLXArray([Int32(4), 19, 73, 12, 88, 31], [1, 6])

        model.setForcePureMLX(false)
        let metalOut = model.forwardHiddenAndLogits(prompt, cache: nil)
        model.setForcePureMLX(true)
        let pureOut = model.forwardHiddenAndLogits(prompt, cache: nil)
        model.setForcePureMLX(false)
        eval(metalOut.hidden, metalOut.logits, pureOut.logits)
        #expect(DeepseekV41TestMath.greedyTokens(metalOut.logits) == DeepseekV41TestMath.greedyTokens(pureOut.logits))
        #expect(DeepseekV41TestMath.maxAbsDiff(metalOut.logits, pureOut.logits) <= 1e-3)

        let streams = DeepseekV4HyperConnection.expandStreams(model.model.embedTokens(prompt), rate: cfg.hcMult)
        let gates = model.model.layers[0].hcAttn.computeGates(streams)
        eval(gates.hRes)
        let flatRes = gates.hRes.asArray(Float.self)
        for pos in 0 ..< 6 {
            let mat = Array(flatRes[(pos * 16) ..< ((pos + 1) * 16)])
            let dev = SinkhornHyperConnectionCore.rowAndColumnDeviations(matrix: mat, size: 4)
            #expect(dev.minEntry >= 0 && dev.maxRowError <= 5e-3 && dev.maxColError <= 5e-3)
        }

        let probe = DeepseekV41RouteProbe()
        _ = model.forwardWithProbe(prompt, cache: nil, probe: probe)
        let expectedHash0 = [4, 19, 73, 12, 88, 31].flatMap { tok in
            SinkhornHyperConnectionCore.hashRouteExpertIndices(
                tokenID: tok, layerIdx: 0, expertCount: cfg.nRoutedExperts, topK: cfg.numExpertsPerTok
            ).map { Int32($0) }
        }
        #expect(probe.topKIndices[0] == expectedHash0)
        #expect((model.model.layers[0].mlp as? DeepseekV4SparseMoE)?.gate == nil)
        #expect((model.model.layers[2].mlp as? DeepseekV4SparseMoE)?.gate != nil)

        let nextIds = MLXArray([Int32(19), 73, 12, 88, 31, 55], [1, 6])
        let fullMTP = try #require(model.forwardMTP(nextTokens: nextIds, hiddenStates: metalOut.hidden, cache: nil))
        let mtpCache = try (0 ..< cfg.numNextnPredictLayers).map { idx in
            try makeHybridAttentionKVCache(
                parameters: nil,
                slidingWindow: cfg.slidingWindow,
                usesSlidingWindow: cfg.usesSlidingWindow(layer: cfg.numHiddenLayers + idx)
            )
        }
        let steppedSlices = try (0 ..< 6).map { i in
            try #require(model.forwardMTP(
                nextTokens: nextIds[0..., i ..< (i + 1)],
                hiddenStates: metalOut.hidden[0..., i ..< (i + 1), 0...],
                cache: mtpCache
            ))
        }
        let steppedMTP = concatenated(steppedSlices, axis: 1)
        eval(fullMTP, steppedMTP)
        #expect(DeepseekV41TestMath.greedyTokens(fullMTP) == DeepseekV41TestMath.greedyTokens(steppedMTP))
        #expect(DeepseekV41TestMath.maxAbsDiff(fullMTP, steppedMTP) <= 1e-3)
    }

    @Test("Resident vs ExpertStreamingLoader streamed MoE matches greedy tokens and VLM prepare on tiny deepseek_v41 checkpoint")
    func residentVsExpertStreamingGreedyAndVLMParity() async throws {
        await MLXInferenceEngine.registerAliases()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("dsv41-stream-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try Data(DeepseekV4Model.tinyV41VisionConfigJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
        let seeded = try DeepseekV41TestMath.makeSeededV41Model(seed: 97417)
        try save(
            arrays: Dictionary(uniqueKeysWithValues: seeded.parameters().flattened()),
            url: dir.appendingPathComponent("model.safetensors")
        )
        #expect(ExpertStreamingLoader.canStream(dir))

        let residentContainer = try await loadModelContainer(from: dir, using: ByteTokenizerLoader())
        let resident = try await ExpertStreamingParityTests.outputs(residentContainer)
        let fullStreamed = try await ExpertStreamingParityTests.streamed(dir, cache: ByteCount(1 << 30))
        let expertBytes = try #require(await fullStreamed.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })

        for budget in [ByteCount(1 << 30), max(ByteCount(1), expertBytes / 2)] {
            let container = budget == ByteCount(1 << 30)
                ? fullStreamed
                : try await ExpertStreamingParityTests.streamed(dir, cache: budget)
            let streamed = try await ExpertStreamingParityTests.outputs(container)
            let gap = DeepseekV41TestMath.maxAbsDiff(streamed.logits, resident.logits)
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(gap <= 1e-4)
            #expect(streamed.tokens == resident.tokens)
            #expect(stats.misses > 0)
        }

        let pixels = withRandomState(MLXRandom.RandomState(seed: 97418)) {
            let arr = MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.2)
            eval(arr)
            return arr.asArray(Float.self)
        }
        let imgTok = Int32(seeded.configuration.resolvedImageTokenId)
        let mmTokens: [Int32] = [2, imgTok, imgTok, imgTok, imgTok, 11]
        let residentMM = try await Self.prepareMultimodalLogits(in: residentContainer, tokens: mmTokens, pixels: pixels)
        let streamedMM = try await Self.prepareMultimodalLogits(in: fullStreamed, tokens: mmTokens, pixels: pixels)
        #expect(DeepseekV41TestMath.maxAbsDiff(residentMM, streamedMM) <= 1e-4)
    }

    private static func prepareMultimodalLogits(
        in container: ModelContainer,
        tokens: [Int32],
        pixels: [Float]
    ) async throws -> [Float] {
        try await container.perform { ctx in
            let dsv4 = try #require(ctx.model as? DeepseekV4Model)
            let mmInput = LMInput(
                text: LMInput.Text(tokens: MLXArray(tokens)[.newAxis]),
                image: LMInput.ProcessedImage(pixels: MLXArray(pixels, [1, 16, 16, 3]))
            )
            guard case .logits(let out) = try dsv4.prepare(mmInput, cache: try dsv4.newCache(parameters: nil), windowSize: 4) else {
                throw BasaltError.inferenceError("expected multimodal logits")
            }
            let f32 = out.logits.asType(.float32).flattened()
            eval(f32)
            return f32.asArray(Float.self)
        }
    }
}
