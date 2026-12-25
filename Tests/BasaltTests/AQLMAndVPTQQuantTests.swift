import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("HF AQLM multi-codebook and VPTQ vector quantization detectors and canonical importers (#1756)")
struct AQLMAndVPTQQuantTests {
    @Test("HFAQLMVPTQParser parses upstream aqlm and vptq configs and rejects invalid parameters")
    func parserCoverageAndValidation() throws {
        let aqlmJSON = """
        {"quantization_config":{"quant_method":"aqlm","num_codebooks":2,"nbits_per_codebook":8,"in_group_size":8,"out_group_size":1,"linear_weights_not_to_quantize":["lm_head"]}}
        """
        let aqlmParsed = try #require(try HFAQLMVPTQParser.parse(configData: Data(aqlmJSON.utf8)))
        guard case .aqlm(let aqlmCfg) = aqlmParsed else {
            Issue.record("Expected aqlm format")
            return
        }
        #expect(aqlmCfg.numCodebooks == 2 && aqlmCfg.nbitsPerCodebook == 8 && aqlmCfg.codebookSize == 256)
        #expect(aqlmCfg.inGroupSize == 8 && aqlmCfg.outGroupSize == 1 && aqlmCfg.effectiveBPW == 2.0)
        #expect(aqlmCfg.detectedFormatLabel == "hf:aqlm:2x8:1x8")
        #expect(aqlmCfg.isIgnored("lm_head") && !aqlmCfg.isIgnored("model.layers.0.self_attn.q_proj"))

        let vptqJSON = """
        {"text_config":{"quantization_config":{"quant_method":"vptq","vector_lens":[-1,8],"num_centroids":[65536],"num_res_centroids":[256],"group_num":1,"enable_norm":true,"enable_perm":true,"modules_to_not_convert":["model.embed_tokens"]}}}
        """
        let vptqParsed = try #require(try HFAQLMVPTQParser.parse(configData: Data(vptqJSON.utf8)))
        guard case .vptq(let vptqCfg) = vptqParsed else {
            Issue.record("Expected vptq format")
            return
        }
        #expect(vptqCfg.vectorLen == 8 && vptqCfg.numCentroids == 65536 && vptqCfg.numResCentroids == 256)
        #expect(vptqCfg.enableNorm && vptqCfg.enablePerm && vptqCfg.hasResidual)
        #expect(abs(vptqCfg.effectiveBPW - 3.0) < 1e-9)
        #expect(vptqCfg.detectedFormatLabel == "hf:vptq:8:65536+256")
        #expect(vptqCfg.isIgnored("model.embed_tokens"))

        let nonTargetJSON = #"{"quantization_config":{"quant_method":"awq","bits":4}}"#
        #expect(try HFAQLMVPTQParser.parse(configData: Data(nonTargetJSON.utf8)) == nil)

        let badBitsJSON = #"{"quantization_config":{"quant_method":"aqlm","nbits_per_codebook":17}}"#
        #expect(throws: BasaltError.self) { _ = try HFAQLMVPTQParser.parse(configData: Data(badBitsJSON.utf8)) }

        let badVecJSON = #"{"quantization_config":{"quant_method":"vptq","vector_len":0,"num_centroids":16}}"#
        #expect(throws: BasaltError.self) { _ = try HFAQLMVPTQParser.parse(configData: Data(badVecJSON.utf8)) }
    }

    @Test("AQLM additive multi-codebook reconstruction matches reference across scales and out/in group shapes")
    func aqlmMultiCodebookReconstruction() throws {
        let config = HFAQLMConfig(numCodebooks: 2, nbitsPerCodebook: 3, inGroupSize: 4, outGroupSize: 2)
        let (numOutGroups, numInGroups) = (2, 2)
        let codebooks = MLXRandom.normal([2, 8, 2, 4], key: MLXRandom.key(42)).asType(.float32)
        let codesData: [Int16] = [0, 7, 3, 2, 5, 1, 6, 4]
        let codes = MLXArray(codesData, [numOutGroups, numInGroups, 2])
        let rowScale = MLXArray([Float(0.5), 1.0, 1.5, 2.0], [4, 1, 1, 1])

        let decoded = try HFExternalQuantImporter.dequantizeAQLM(
            codes: codes, codebooks: codebooks, scale: rowScale, config: config, dtype: .float32
        ).asArray(Float.self)

        let booksHost = codebooks.asArray(Float.self)
        let scalesHost = rowScale.asArray(Float.self)
        for og in 0 ..< numOutGroups {
            for ig in 0 ..< numInGroups {
                let c0 = Int(codesData[(og * numInGroups + ig) * 2])
                let c1 = Int(codesData[(og * numInGroups + ig) * 2 + 1])
                for r in 0 ..< 2 {
                    for c in 0 ..< 4 {
                        let outRow = og * 2 + r
                        let outCol = ig * 4 + c
                        let expected = (booksHost[c0 * 8 + r * 4 + c] + booksHost[64 + c1 * 8 + r * 4 + c]) * scalesHost[outRow]
                        #expect(abs(decoded[outRow * 8 + outCol] - expected) <= 1e-6)
                    }
                }
            }
        }
    }

    @Test("AQLM signed-index decoding follows exact PyTorch int16 to uint16 wrap convention and rejects OOB indices")
    func aqlmSignedInt16WrapAndBounds() throws {
        #expect(try HFAQLMDecoder.decodeSignedIndex(Int16(0), codebookSize: 65536) == 0)
        #expect(try HFAQLMDecoder.decodeSignedIndex(Int16(32767), codebookSize: 65536) == 32767)
        #expect(try HFAQLMDecoder.decodeSignedIndex(Int16(-32768), codebookSize: 65536) == 32768)
        #expect(try HFAQLMDecoder.decodeSignedIndex(Int16(-1), codebookSize: 65536) == 65535)

        let config16 = HFAQLMConfig(numCodebooks: 1, nbitsPerCodebook: 16, inGroupSize: 1, outGroupSize: 1)
        var bookData = [Float](repeating: 0, count: 65536)
        bookData[0] = 1.25
        bookData[32768] = -2.5
        bookData[65535] = 4.75
        let out = try HFExternalQuantImporter.dequantizeAQLM(
            codes: MLXArray([Int16(0), -32768, -1, 32767], [2, 2, 1]),
            codebooks: MLXArray(bookData, [1, 65536, 1, 1]),
            config: config16,
            dtype: .float32
        ).asArray(Float.self)
        #expect(out == [1.25, -2.5, 4.75, 0.0])

        let config8 = HFAQLMConfig(numCodebooks: 1, nbitsPerCodebook: 8, inGroupSize: 1, outGroupSize: 1)
        var book8 = [Float](repeating: 0, count: 256)
        book8[255] = 3.5
        let wrapped8 = try HFExternalQuantImporter.dequantizeAQLM(
            codes: MLXArray([Int8(-1)], [1, 1, 1]),
            codebooks: MLXArray(book8, [1, 256, 1, 1]),
            config: config8,
            dtype: .float32
        ).asArray(Float.self)
        #expect(wrapped8 == [3.5])

        #expect(throws: BasaltError.self) { _ = try HFAQLMDecoder.decodeSignedIndex(Int16(-1), codebookSize: 256) }
        #expect(throws: BasaltError.self) { _ = try HFAQLMDecoder.decodeSignedIndex(Int32(-1), isInt16Wrapped: false, codebookSize: 65536) }
        #expect(throws: BasaltError.self) { _ = try HFAQLMDecoder.checkedMul(Int.max / 2, 4, label: "overflow", path: "aqlm") }
    }

    @Test("VPTQ decoder reconstructs centroids, residual centroids, per-channel affine norm, padding, and inverse perm")
    func vptqFullPipelineReconstruction() throws {
        let (k1, k2) = MLXRandom.split(key: MLXRandom.key(77))
        let centroids = MLXRandom.normal([6, 4], key: k1).asType(.float32)
        let resCentroids = MLXRandom.normal([4, 4], key: k2).asType(.float32)
        let indices = MLXArray([Int32(0), 2, 5, 1, 3, 4, 2, 0], [2, 4])
        let resIndices = MLXArray([Int32(3), 1, 0, 2, 2, 0, 3, 1], [2, 4])
        let scale = MLXArray([Float(0.5), 1.0, 1.5, 2.0, 0.25, 0.75], [6])
        let bias = MLXArray([Float(-0.5), 0.1, 0.2, -0.3, 0.4, 0.0], [6])
        let extras = HFVPTQExtras(
            residual: HFVPTQResidualTensors(indices: resIndices, centroids: resCentroids),
            affine: HFVPTQAffineTensors(scale: scale, bias: bias),
            perm: MLXArray([Int32(2), 0, 3, 1], [4])
        )
        let decoded = try HFExternalQuantImporter.dequantizeVPTQ(indices: indices, centroids: centroids, extras: extras, dtype: .float32)
        #expect(decoded.shape == [6, 4])
        let outHost = decoded.asArray(Float.self)
        let cHost = centroids.asArray(Float.self)
        let rcHost = resCentroids.asArray(Float.self)
        let idxHost = indices.asArray(Int32.self)
        let rIdxHost = resIndices.asArray(Int32.self)
        let sHost = scale.asArray(Float.self)
        let bHost = bias.asArray(Float.self)
        let invPerm = [1, 3, 0, 2]
        for row in 0 ..< 6 {
            let (v, k) = (row / 4, row % 4)
            for col in 0 ..< 4 {
                let srcCol = invPerm[col]
                let expected = (cHost[Int(idxHost[v * 4 + srcCol]) * 4 + k] + rcHost[Int(rIdxHost[v * 4 + srcCol]) * 4 + k]) * sHost[row] + bHost[row]
                #expect(abs(outHost[row * 4 + col] - expected) <= 1e-6)
            }
        }
    }
}

extension AQLMAndVPTQQuantTests {
    @Test("AQLM and VPTQ decoders reject out-of-bounds indices, invalid permutations, and mismatched shapes")
    func validationRejections() {
        let aqlmCfg = HFAQLMConfig(numCodebooks: 1, nbitsPerCodebook: 4, inGroupSize: 2, outGroupSize: 2)
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeAQLM(
                codes: MLXArray([Int32(0)], [1, 1]), codebooks: MLXArray.zeros([1, 4, 2, 2], dtype: .float32), config: aqlmCfg
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeAQLM(
                codes: MLXArray([Int32(4)], [1, 1, 1]), codebooks: MLXArray.zeros([1, 4, 2, 2], dtype: .float32), config: aqlmCfg
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeAQLM(
                codes: MLXArray([Int32(0)], [1, 1, 1]), codebooks: MLXArray.zeros([1, 4, 2, 2], dtype: .float32),
                scale: MLXArray.zeros([3], dtype: .float32), config: aqlmCfg
            )
        }
        #expect(throws: BasaltError.self) { _ = try HFVPTQDecoder.invertPermutation([0, 0, 2], length: 3) }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeVPTQ(
                indices: MLXArray([Int32(5)], [1, 1]), centroids: MLXArray.zeros([4, 2], dtype: .float32)
            )
        }
        #expect(throws: BasaltError.self) {
            let badRes = HFVPTQResidualTensors(indices: MLXArray([Int32(0)], [1, 1]), centroids: MLXArray.zeros([2, 3], dtype: .float32))
            _ = try HFExternalQuantImporter.dequantizeVPTQ(
                indices: MLXArray([Int32(0)], [1, 1]), centroids: MLXArray.zeros([4, 2], dtype: .float32), extras: .init(residual: badRes)
            )
        }
    }

    @Test("Canonical safetensors export round-trips both AQLM and VPTQ directories cleanly")
    func canonicalDirectoryExportRoundTrips() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-1756-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try verifyAQLMDirectoryExport(root: root)
        try verifyVPTQDirectoryExport(root: root)
    }

    private func verifyAQLMDirectoryExport(root: URL) throws {
        let (src, dst) = (root.appending(component: "aqlm-src"), root.appending(component: "aqlm-dst"))
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "aqlm", "num_codebooks": 2, "nbits_per_codebook": 4, "in_group_size": 2, "out_group_size": 1],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: src.appending(component: "config.json"))
        let books = MLXRandom.normal([2, 8, 1, 2], key: MLXRandom.key(11)).asType(.float32)
        let codes = MLXArray([Int16(0), 1, 2, 3, 4, 5, 6, 7], [2, 2, 2])
        let scales = MLXArray([Float(0.5), 1.5], [2, 1, 1, 1])
        try save(
            arrays: [
                "model.layers.0.self_attn.q_proj.codes": codes,
                "model.layers.0.self_attn.q_proj.codebooks": books,
                "model.layers.0.self_attn.q_proj.scales": scales,
                "model.norm.weight": MLXArray([Float(1.0), 1.0, 1.0, 1.0], [4]).asType(.float32),
            ],
            url: src.appending(component: "model.safetensors")
        )
        let summary = try HFExternalQuantImporter.exportAQLMVPTQCanonicalDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 2 && summary.shards == 1)
        let exported = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let weight = try #require(exported["model.layers.0.self_attn.q_proj.weight"])
        #expect(weight.shape == [2, 4] && exported["model.layers.0.self_attn.q_proj.codes"] == nil)
        let ref = try HFExternalQuantImporter.dequantizeAQLM(
            codes: codes, codebooks: books, scale: scales,
            config: HFAQLMConfig(numCodebooks: 2, nbitsPerCodebook: 4, inGroupSize: 2, outGroupSize: 1), dtype: .float32
        )
        #expect(max(abs(weight - ref)).item(Float.self) <= 1e-6)
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }

    private func verifyVPTQDirectoryExport(root: URL) throws {
        let (src, dst) = (root.appending(component: "vptq-src"), root.appending(component: "vptq-dst"))
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "vptq", "vector_lens": [-1, 2], "num_centroids": 4, "num_res_centroids": 2, "enable_norm": true, "enable_perm": true],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: src.appending(component: "config.json"))
        let (k1, k2) = MLXRandom.split(key: MLXRandom.key(23))
        let centroids = MLXRandom.normal([1, 4, 2], key: k1).asType(.float32)
        let resCentroids = MLXRandom.normal([1, 2, 2], key: k2).asType(.float32)
        let indices = MLXArray([Int32(0), 1, 2, 3, 2, 0], [2, 3])
        let resIndices = MLXArray([Int32(1), 0, 1, 0, 1, 0], [2, 3])
        let wScale = MLXArray([Float(1.0), 0.5, 2.0, 1.25], [4])
        let wBias = MLXArray([Float(0.1), -0.2, 0.3, 0.0], [4])
        let perm = MLXArray([Int32(1), 2, 0], [3])
        try save(
            arrays: [
                "model.layers.0.mlp.down_proj.indices": indices,
                "model.layers.0.mlp.down_proj.centroids.weight": centroids,
                "model.layers.0.mlp.down_proj.res_indices": resIndices,
                "model.layers.0.mlp.down_proj.res_centroids.weight": resCentroids,
                "model.layers.0.mlp.down_proj.weight_scale": wScale,
                "model.layers.0.mlp.down_proj.weight_bias": wBias,
                "model.layers.0.mlp.down_proj.perm": perm,
                "model.layers.0.mlp.down_proj.bias": MLXArray([Float(0.5), 0.5, 0.5, 0.5], [4]).asType(.float32),
            ],
            url: src.appending(component: "model.safetensors")
        )
        let summary = try HFExternalQuantImporter.exportAQLMVPTQCanonicalDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 2 && summary.shards == 1)
        let exported = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let weight = try #require(exported["model.layers.0.mlp.down_proj.weight"])
        #expect(weight.shape == [4, 3] && exported["model.layers.0.mlp.down_proj.indices"] == nil)
        #expect(exported["model.layers.0.mlp.down_proj.bias"]?.shape == [4])
        let extras = HFVPTQExtras(
            residual: HFVPTQResidualTensors(indices: resIndices, centroids: resCentroids),
            affine: HFVPTQAffineTensors(scale: wScale, bias: wBias), perm: perm
        )
        let ref = try HFExternalQuantImporter.dequantizeVPTQ(indices: indices, centroids: centroids, extras: extras, dtype: .float32)
        #expect(max(abs(weight - ref)).item(Float.self) <= 1e-6)
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }
}
