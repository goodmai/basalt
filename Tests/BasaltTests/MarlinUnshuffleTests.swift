import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GPTQ-Marlin and AWQ-Marlin inverse tile unshuffle & canonical importer (#1749)")
struct MarlinUnshuffleTests {
    private static func packWeightsForTest(
        logicalQ: [UInt8],
        geometry: MarlinGeometry
    ) -> [UInt32] {
        let perm = MarlinUnshuffleCore.weightPermutation(bits: geometry.bits)
        let packFactor = geometry.bits.packFactor
        let bitWidth = UInt32(geometry.bits.rawValue)
        let mask = geometry.bits.mask
        let wordsPerTile = MarlinUnshuffleCore.tileElements / packFactor
        var packed = [UInt32](repeating: 0, count: geometry.kTiles * geometry.nTiles * wordsPerTile)
        for kt in 0 ..< geometry.kTiles {
            for nt in 0 ..< geometry.nTiles {
                var sub = [UInt8](repeating: 0, count: MarlinUnshuffleCore.tileElements)
                for subtile in 0 ..< 4 {
                    for row in 0 ..< MarlinUnshuffleCore.tileK {
                        let srcRow = kt * MarlinUnshuffleCore.tileK + row
                        for colInSub in 0 ..< 16 {
                            let srcCol = nt * MarlinUnshuffleCore.tileN + subtile * 16 + colInSub
                            sub[subtile * MarlinUnshuffleCore.subtileSize + row * 16 + colInSub] = logicalQ[srcRow * geometry.outFeatures + srcCol]
                        }
                    }
                }
                let baseWord = (kt * geometry.nTiles + nt) * wordsPerTile
                for w in 0 ..< wordsPerTile {
                    var word: UInt32 = 0
                    for b in 0 ..< packFactor {
                        let val = UInt32(sub[perm[w * packFactor + b]]) & mask
                        word |= val << (UInt32(b) * bitWidth)
                    }
                    packed[baseWord + w] = word
                }
            }
        }
        return packed
    }

    private static func packScalesForTest(logicalS: [Float], geometry: MarlinGeometry) -> [Float] {
        let table = geometry.isChannelWise ? MarlinUnshuffleCore.scalePermSingle : MarlinUnshuffleCore.scalePerm
        let width = table.count
        var packed = [Float](repeating: 0, count: logicalS.count)
        for chunk in stride(from: 0, to: logicalS.count, by: width) {
            for offset in 0 ..< width {
                packed[chunk + offset] = logicalS[chunk + table[offset]]
            }
        }
        return packed
    }

    private static func packZeroPointsForTest(logicalZP: [UInt8], geometry: MarlinGeometry) -> [UInt32] {
        let scalePerm = MarlinUnshuffleCore.scalePerm
        var permuted = [UInt8](repeating: 0, count: logicalZP.count)
        for chunk in stride(from: 0, to: logicalZP.count, by: scalePerm.count) {
            for offset in 0 ..< scalePerm.count {
                permuted[chunk + offset] = logicalZP[chunk + scalePerm[offset]]
            }
        }
        let packFactor = geometry.bits.packFactor
        let bitWidth = UInt32(geometry.bits.rawValue)
        let mask = geometry.bits.mask
        let interleave = geometry.bits.interleave
        let wordCount = logicalZP.count / packFactor
        var packed = [UInt32](repeating: 0, count: wordCount)
        for w in 0 ..< wordCount {
            var word: UInt32 = 0
            let base = w * packFactor
            for b in 0 ..< packFactor {
                let val = UInt32(permuted[base + interleave[b]]) & mask
                word |= val << (UInt32(b) * bitWidth)
            }
            packed[w] = word
        }
        return packed
    }

    private static func referenceOutputMajor(
        logicalQ: [UInt8],
        logicalS: [Float],
        logicalZP: [UInt8],
        gIdx: [Int32]?,
        perm: [Int32]?,
        geometry: MarlinGeometry
    ) -> [Float] {
        let k = geometry.inFeatures
        let n = geometry.outFeatures
        var out = [Float](repeating: 0, count: n * k)
        for row in 0 ..< k {
            let origRow = perm.map { Int($0[row]) } ?? row
            let group = gIdx.map { Int($0[origRow]) } ?? (row / geometry.effectiveGroupSize)
            for col in 0 ..< n {
                let q = Float(logicalQ[row * n + col])
                let zp = Float(logicalZP[group * n + col])
                out[col * k + origRow] = (q - zp) * logicalS[group * n + col]
            }
        }
        return out
    }

    private static func randomUInt8(count: Int, upperBound: Int, seed: UInt64) -> [UInt8] {
        let raw = MLXRandom.uniform(low: 0, high: Float(upperBound), [count], key: MLXRandom.key(seed)).asType(.int32)
        return raw.asArray(Int32.self).map { UInt8(min(upperBound - 1, max(0, Int($0)))) }
    }

    @Test("MarlinConfig parses GPTQ-Marlin and AWQ-Marlin configs and rejects non-Marlin or unsupported bit widths")
    func configParsingAndValidation() throws {
        let gptqJSON = #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":4,"group_size":128,"sym":true,"desc_act":true,"ignored_layers":["lm_head"]}}"#
        let gptq = try #require(try MarlinConfig.parse(configData: Data(gptqJSON.utf8)))
        #expect(gptq.method == .gptq && gptq.bits == .int4 && gptq.groupSize == 128 && gptq.symmetric && gptq.activationOrder)
        #expect(gptq.isIgnored("lm_head") && !gptq.isIgnored("model.layers.0.mlp.down_proj"))
        #expect(gptq.detectedFormatLabel == "hf:gptq-marlin:4:128")

        let awqJSON = #"{"quantization_config":{"quant_method":"awq","checkpoint_format":"marlin","bits":8,"group_size":-1,"zero_point":true}}"#
        let awq = try #require(try MarlinConfig.parse(configData: Data(awqJSON.utf8)))
        #expect(awq.method == .awq && awq.bits == .int8 && awq.groupSize == -1 && !awq.symmetric)
        #expect(awq.detectedFormatLabel == "hf:awq-marlin:8:-1")

        let awqVersionJSON = #"{"quantization_config":{"quant_method":"awq","version":"marlin","bits":4,"group_size":128,"zero_point":false}}"#
        let awqV = try #require(try MarlinConfig.parse(configData: Data(awqVersionJSON.utf8)))
        #expect(awqV.method == .awq && awqV.symmetric)

        let plainGPTQ = #"{"quantization_config":{"quant_method":"gptq","bits":4,"group_size":128}}"#
        #expect(try MarlinConfig.parse(configData: Data(plainGPTQ.utf8)) == nil)

        let badBits = #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":3,"group_size":128}}"#
        #expect(throws: BasaltError.self) {
            _ = try MarlinConfig.parse(configData: Data(badBits.utf8))
        }

        let badGroup = #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":4,"group_size":-2}}"#
        #expect(throws: BasaltError.self) {
            _ = try MarlinConfig.parse(configData: Data(badGroup.utf8))
        }
    }

    @Test("Marlin weight and scale permutation tables are exact bijections")
    func permutationTablesAreBijections() {
        for bits in MarlinBitWidth.allCases {
            let perm = MarlinUnshuffleCore.weightPermutation(bits: bits)
            let inv = MarlinUnshuffleCore.inverseWeightPermutation(bits: bits)
            #expect(perm.count == 1024 && Set(perm).count == 1024)
            #expect(inv.count == 1024 && Set(inv).count == 1024)
            for i in 0 ..< 1024 {
                #expect(perm[inv[i]] == i && inv[perm[i]] == i)
            }
        }
        #expect(MarlinUnshuffleCore.scalePerm.count == 64 && Set(MarlinUnshuffleCore.scalePerm).count == 64)
        #expect(MarlinUnshuffleCore.scalePermSingle.count == 32 && Set(MarlinUnshuffleCore.scalePermSingle).count == 32)
        for i in 0 ..< 64 {
            #expect(MarlinUnshuffleCore.scalePerm[MarlinUnshuffleCore.scalePerm[i]] == i)
        }
    }
}

extension MarlinUnshuffleTests {
    @Test(
        "Forward-to-inverse tile round-trip matches exactly for 4-bit and 8-bit symmetric/asymmetric layouts",
        arguments: [
            (MarlinBitWidth.int4, true, -1),
            (MarlinBitWidth.int4, false, -1),
            (MarlinBitWidth.int4, true, 128),
            (MarlinBitWidth.int4, false, 128),
            (MarlinBitWidth.int8, true, -1),
            (MarlinBitWidth.int8, false, -1),
            (MarlinBitWidth.int8, true, 128),
            (MarlinBitWidth.int8, false, 128),
        ]
    )
    func forwardInverseRoundTrip(bits: MarlinBitWidth, symmetric: Bool, groupSize: Int) throws {
        let k = 256
        let n = 128
        let geometry = try MarlinGeometry.resolve(inFeatures: k, outFeatures: n, bits: bits, groupSize: groupSize)
        let seed = UInt64(bits.rawValue * 1000 + (symmetric ? 10 : 20) + (groupSize == -1 ? 1 : 2))
        let maxQ = Int(bits.mask) + 1
        let logicalQ = Self.randomUInt8(count: k * n, upperBound: maxQ, seed: seed)
        let logicalS = MLXRandom.uniform(low: 0.1, high: 1.5, [geometry.numGroups * n], key: MLXRandom.key(seed + 1)).asArray(Float.self)
        let logicalZP: [UInt8] = symmetric
            ? [UInt8](repeating: bits.symmetricZeroPoint, count: geometry.numGroups * n)
            : Self.randomUInt8(count: geometry.numGroups * n, upperBound: maxQ, seed: seed + 2)

        let packedQ = Self.packWeightsForTest(logicalQ: logicalQ, geometry: geometry)
        let packedS = Self.packScalesForTest(logicalS: logicalS, geometry: geometry)
        let packedZP = symmetric ? nil : Self.packZeroPointsForTest(logicalZP: logicalZP, geometry: geometry)

        #expect(try MarlinUnshuffleCore.unshuffleWeights(packed: packedQ, geometry: geometry) == logicalQ)
        #expect(try MarlinUnshuffleCore.unshuffleScales(packed: packedS, geometry: geometry) == logicalS)
        if let packedZP {
            #expect(try MarlinUnshuffleCore.unshuffleZeroPoints(packed: packedZP, geometry: geometry) == logicalZP)
        }

        let expected = Self.referenceOutputMajor(
            logicalQ: logicalQ, logicalS: logicalS, logicalZP: logicalZP, gIdx: nil, perm: nil, geometry: geometry
        )
        let config = MarlinConfig(method: symmetric ? .gptq : .awq, bits: bits, groupSize: groupSize, symmetric: symmetric)
        let decoded = try HFExternalQuantImporter.dequantizeMarlin(
            qweight: MLXArray(packedQ, geometry.qweightShape).view(dtype: .int32),
            scales: MLXArray(packedS, geometry.scalesShape),
            qzeros: packedZP.map { MLXArray($0, geometry.qzerosShape).view(dtype: .int32) },
            config: config,
            dtype: .float32
        ).asArray(Float.self)
        #expect(decoded == expected)
    }

    @Test("Activation-order g_idx and perm unshuffling reconstructs original unsorted input rows")
    func activationOrderGIdxAndPermRoundTrip() throws {
        let k = 256
        let n = 64
        for bits in MarlinBitWidth.allCases {
            let geometry = try MarlinGeometry.resolve(inFeatures: k, outFeatures: n, bits: bits, groupSize: 128)
            let seed = UInt64(42 + bits.rawValue * 10)
            let maxQ = Int(bits.mask) + 1
            let logicalQ = Self.randomUInt8(count: k * n, upperBound: maxQ, seed: seed)
            let logicalS = MLXRandom.uniform(low: 0.25, high: 1.0, [geometry.numGroups * n], key: MLXRandom.key(seed + 1)).asArray(Float.self)
            let logicalZP = Self.randomUInt8(count: geometry.numGroups * n, upperBound: maxQ, seed: seed + 2)
            let gIdx: [Int32] = (0 ..< k).map { Int32(($0 * 3 + 1) % geometry.numGroups) }
            let perm: [Int32] = (0 ..< Int32(k)).sorted { lhs, rhs in
                let lg = gIdx[Int(lhs)]
                let rg = gIdx[Int(rhs)]
                return lg == rg ? lhs < rhs : lg < rg
            }
            let packedQ = Self.packWeightsForTest(logicalQ: logicalQ, geometry: geometry)
            let packedS = Self.packScalesForTest(logicalS: logicalS, geometry: geometry)
            let packedZP = Self.packZeroPointsForTest(logicalZP: logicalZP, geometry: geometry)

            let expected = Self.referenceOutputMajor(
                logicalQ: logicalQ, logicalS: logicalS, logicalZP: logicalZP, gIdx: gIdx, perm: perm, geometry: geometry
            )
            let decoded = try HFExternalQuantImporter.dequantizeMarlin(
                qweight: MLXArray(packedQ, geometry.qweightShape).view(dtype: .int32),
                scales: MLXArray(packedS, geometry.scalesShape),
                qzeros: MLXArray(packedZP, geometry.qzerosShape).view(dtype: .int32),
                indices: MarlinMLXIndices(gIdx: MLXArray(gIdx, [k]), perm: MLXArray(perm, [k])),
                config: MarlinConfig(method: .gptq, bits: bits, groupSize: 128, symmetric: false, activationOrder: true),
                dtype: .float32
            ).asArray(Float.self)
            #expect(decoded == expected)
        }
    }
}

extension MarlinUnshuffleTests {
    @Test("Malformed tile dimensions, mismatched shapes, bad dtypes, and invalid indices are rejected")
    func malformedInputRejection() throws {
        #expect(throws: BasaltError.self) {
            _ = try MarlinGeometry.resolve(inFeatures: 24, outFeatures: 64, bits: .int4, groupSize: -1)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinGeometry.resolve(inFeatures: 128, outFeatures: 48, bits: .int4, groupSize: -1)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinGeometry.resolve(inFeatures: 192, outFeatures: 64, bits: .int4, groupSize: 128)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinGeometry.infer(qweightShape: [8, 15], bits: .int4, groupSize: 128)
        }

        let geometry = try MarlinGeometry.resolve(inFeatures: 128, outFeatures: 64, bits: .int4, groupSize: 128)
        let badQ = [UInt32](repeating: 0, count: 10)
        #expect(throws: BasaltError.self) {
            _ = try MarlinUnshuffleCore.unshuffleWeights(packed: badQ, geometry: geometry)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinUnshuffleCore.unshuffleScales(packed: [Float](repeating: 1, count: 32), geometry: geometry)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinUnshuffleCore.unshuffleZeroPoints(packed: [UInt32](repeating: 0, count: 4), geometry: geometry)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinUnshuffleCore.validateRowIndices([0, 0, 1, 2], expectedCount: 4, upperBound: 4, label: "perm", requireBijection: true)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinUnshuffleCore.validateRowIndices([0, 2, 1, 0], expectedCount: 4, upperBound: 2, label: "g_idx")
        }
        let cfg = MarlinConfig(method: .gptq, bits: .int4, groupSize: 128, symmetric: true)
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeMarlin(
                qweight: MLXArray([Float](repeating: 0, count: 8 * 128), geometry.qweightShape),
                scales: MLXArray([Float](repeating: 1, count: 64), geometry.scalesShape),
                config: cfg,
                dtype: .float32
            )
        }
    }

    @Test("Canonical directory export writes clean dense shards for GPTQ-Marlin and AWQ-Marlin checkpoints")
    func canonicalDirectoryExportParity() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-marlin-1749-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        try verifyDirectoryExport(
            root: root,
            name: "gptq-marlin",
            cfg: [
                "model_type": "qwen3",
                "quantization_config": ["quant_method": "gptq", "checkpoint_format": "marlin", "bits": 4, "group_size": 128, "sym": true, "desc_act": true],
            ],
            bits: .int4,
            symmetric: true,
            useShortNames: false
        )
        try verifyDirectoryExport(
            root: root,
            name: "awq-marlin",
            cfg: [
                "model_type": "qwen3",
                "quantization_config": ["quant_method": "awq", "checkpoint_format": "marlin", "bits": 8, "group_size": -1, "zero_point": true],
            ],
            bits: .int8,
            symmetric: false,
            useShortNames: true
        )
    }

    private func verifyDirectoryExport(
        root: URL,
        name: String,
        cfg: [String: Any],
        bits: MarlinBitWidth,
        symmetric: Bool,
        useShortNames: Bool
    ) throws {
        let src = root.appending(component: "\(name)-src")
        let dst = root.appending(component: "\(name)-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: cfg).write(to: src.appending(component: "config.json"))

        let (k, n) = (128, 64)
        let groupSize = symmetric ? 128 : -1
        let geometry = try MarlinGeometry.resolve(inFeatures: k, outFeatures: n, bits: bits, groupSize: groupSize)
        let seed = UInt64(bits.rawValue * 10 + (useShortNames ? 500 : 100))
        let maxQ = Int(bits.mask) + 1
        let logicalQ = Self.randomUInt8(count: k * n, upperBound: maxQ, seed: seed)
        let logicalS = MLXRandom.uniform(low: 0.25, high: 1.0, [n], key: MLXRandom.key(seed + 1)).asArray(Float.self)
        let logicalZP = symmetric
            ? [UInt8](repeating: bits.symmetricZeroPoint, count: n)
            : Self.randomUInt8(count: n, upperBound: maxQ, seed: seed + 2)

        let stem = "model.layers.0.self_attn.q_proj"
        var arrays: [String: MLXArray] = [
            stem + (useShortNames ? ".B" : ".qweight"): MLXArray(Self.packWeightsForTest(logicalQ: logicalQ, geometry: geometry), geometry.qweightShape).view(dtype: .int32),
            stem + (useShortNames ? ".s" : ".scales"): MLXArray(Self.packScalesForTest(logicalS: logicalS, geometry: geometry), geometry.scalesShape).asType(.float32),
            stem + ".workspace": MLXArray.zeros([16], dtype: .int32),
            "lm_head.weight": MLXArray([Float](repeating: 0.5, count: 16), [2, 8]).asType(.float32),
        ]
        if !symmetric {
            let zpName = useShortNames ? ".zp" : ".qzeros"
            arrays[stem + zpName] = MLXArray(Self.packZeroPointsForTest(logicalZP: logicalZP, geometry: geometry), geometry.qzerosShape).view(dtype: .int32)
        }
        try save(arrays: arrays, url: src.appending(component: "model.safetensors"))

        let summary = try HFExternalQuantImporter.exportMarlinCanonicalDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 2 && summary.shards == 1)

        let exported = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let dense = try #require(exported[stem + ".weight"])
        #expect(dense.shape == [n, k] && dense.dtype == .float32)
        #expect(exported[stem + ".qweight"] == nil && exported[stem + ".B"] == nil && exported[stem + ".workspace"] == nil)
        let expected = Self.referenceOutputMajor(
            logicalQ: logicalQ, logicalS: logicalS, logicalZP: logicalZP, gIdx: nil, perm: nil, geometry: geometry
        )
        #expect(dense.asArray(Float.self) == expected)

        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }
}
