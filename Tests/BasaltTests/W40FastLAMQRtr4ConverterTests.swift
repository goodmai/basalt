import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W40 Fast LAMQ rtr4 Fused Metal Viterbi Converter (#1779, #228)", .serialized)
struct W40FastLAMQRtr4ConverterTests {
    @Test("Metal Viterbi matches CPU reference bit-for-bit across rtr2, rtr3, rtr4, ht4 and odd chunk counts")
    func viterbiMetalMatchesCPUReferenceBitForBit() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let specs: [(method: String, bits: Int, seed: UInt64)] = [
            ("rtr", 2, 11),
            ("rtr", 3, 29),
            ("rtr", 4, 47),
            ("ht", 4, 83),
            ("rtr", 6, 101),
        ]
        let counts = [1, 7, 255, 257, 4097]
        for spec in specs {
            let fanout = 1 << spec.bits
            let tables = LAMQCodebooks.trellisPredecessorTables(bits: spec.bits)
            let edgeLUT = LAMQCodebooks.trellisEdgeLUT(method: spec.method, bits: spec.bits, seed: spec.seed)
            let predEdgeVals = edgeLUT.take(tables.predEdge.reshaped([-1])).reshaped([16, fanout])
            eval(tables.predState, tables.predCode, tables.predEdge, predEdgeVals)
            for count in counts {
                let zChunks = deterministicChunks(count: count, seed: spec.seed ^ UInt64(count * 31 + spec.bits))
                eval(zChunks)
                let metal = try #require(
                    LAMQCodebooks.viterbiEncodeMetalIfAvailable(
                        zChunks, bits: spec.bits, tables: tables, predEdgeVals: predEdgeVals
                    )
                )
                let cpuRef = Device.withDefaultDevice(.cpu) {
                    LAMQCodebooks.viterbiEncodeChunk(
                        zChunks, fanout: fanout, tables: tables, predEdgeVals: predEdgeVals
                    )
                }
                eval(metal, cpuRef)
                #expect(metal.shape == [count, 8])
                #expect(metal.dtype == .uint8)
                #expect(
                    metal.asArray(UInt8.self) == cpuRef.asArray(UInt8.self),
                    "Code mismatch for \(spec.method)\(spec.bits) count=\(count)"
                )
            }
        }
    }

    @Test("Metal Viterbi matches MLX argMin lower-index tie-breaking on identical, midpoint, and constant costs")
    func tieBreakingMatchesMLXArgMinExactly() throws {
        guard Device.defaultDevice() == .gpu else { return }
        for bits in [2, 3, 4] {
            let fanout = 1 << bits
            let tables = LAMQCodebooks.trellisPredecessorTables(bits: bits)
            let constantVals = MLXArray.full([16, fanout], values: MLXArray(Float(0.5)))
            var symmetricFlat = [Float](repeating: 100.0, count: 16 * fanout)
            for s in 0 ..< 16 {
                symmetricFlat[s * fanout + 1] = -1.0
                symmetricFlat[s * fanout + 2] = 1.0
                if fanout > 3 {
                    symmetricFlat[s * fanout + 3] = -1.0
                }
            }
            let symmetricVals = MLXArray(symmetricFlat, [16, fanout])
            let zeroZ = MLXArray.zeros([33, 8], dtype: .float32)
            let constZ = MLXArray.full([19, 8], values: MLXArray(Float(0.5)))
            for (vals, zInput) in [(constantVals, zeroZ), (constantVals, constZ), (symmetricVals, zeroZ)] {
                eval(vals, zInput)
                let metal = try #require(
                    LAMQCodebooks.viterbiEncodeMetalIfAvailable(
                        zInput, bits: bits, tables: tables, predEdgeVals: vals
                    )
                )
                let cpuRef = Device.withDefaultDevice(.cpu) {
                    LAMQCodebooks.viterbiEncodeChunk(
                        zInput, fanout: fanout, tables: tables, predEdgeVals: vals
                    )
                }
                eval(metal, cpuRef)
                #expect(metal.asArray(UInt8.self) == cpuRef.asArray(UInt8.self))
            }
        }
    }

    @Test("Metal Viterbi handles zero, extreme, non-contiguous, and empty inputs without drift or crash")
    func extremeNonContiguousAndEmptyEdgeCases() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let bits = 4
        let fanout = 16
        let tables = LAMQCodebooks.trellisPredecessorTables(bits: bits)
        let edgeLUT = LAMQCodebooks.trellisEdgeLUT(method: "rtr", bits: bits, seed: 7)
        let predEdgeVals = edgeLUT.take(tables.predEdge.reshaped([-1])).reshaped([16, fanout])
        let empty = MLXArray.zeros([0, 8], dtype: .float32)
        let emptyOut = try #require(
            LAMQCodebooks.viterbiEncodeMetalIfAvailable(empty, bits: bits, tables: tables, predEdgeVals: predEdgeVals)
        )
        #expect(emptyOut.shape == [0, 8] && emptyOut.dtype == .uint8)

        let extremeVals: [Float] = [
            0.0, -0.0, 65_504.0, -65_504.0, 1e-7, -1e-7, 1e20, -1e20,
            -3.2, 3.2, 0.0, 1e-6, -1e-6, 100.0, -100.0, 0.25,
        ]
        let extremeZ = MLXArray(extremeVals, [2, 8])
        let transposedZ = deterministicChunks(count: 37, seed: 55).reshaped([8, 37]).transposed(1, 0)
        for zInput in [extremeZ, transposedZ] {
            eval(zInput)
            let metal = try #require(
                LAMQCodebooks.viterbiEncodeMetalIfAvailable(
                    zInput, bits: bits, tables: tables, predEdgeVals: predEdgeVals
                )
            )
            let cpuRef = Device.withDefaultDevice(.cpu) {
                LAMQCodebooks.viterbiEncodeChunk(
                    zInput, fanout: fanout, tables: tables, predEdgeVals: predEdgeVals
                )
            }
            eval(metal, cpuRef)
            #expect(metal.asArray(UInt8.self) == cpuRef.asArray(UInt8.self))
        }
    }

    @Test("Bounded multi-launch Metal Viterbi and Metal trellis decode match single-launch and CPU bit-for-bit")
    func multiLaunchEncodeAndDecodeParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let count = 4097
        for (method, bits, seed) in [("rtr", 2, UInt64(3)), ("rtr", 3, UInt64(5)), ("rtr", 4, UInt64(9)), ("ht", 4, UInt64(13))] {
            let fanout = 1 << bits
            let tables = LAMQCodebooks.trellisPredecessorTables(bits: bits)
            let edgeLUT = LAMQCodebooks.trellisEdgeLUT(method: method, bits: bits, seed: seed)
            let predEdgeVals = edgeLUT.take(tables.predEdge.reshaped([-1])).reshaped([16, fanout])
            let zChunks = deterministicChunks(count: count, seed: seed ^ 0xA5A5)
            eval(zChunks, predEdgeVals, edgeLUT)
            let single = try #require(
                LAMQCodebooks.viterbiEncodeMetalIfAvailable(
                    zChunks, bits: bits, tables: tables, predEdgeVals: predEdgeVals
                )
            )
            let multi = try #require(
                LAMQCodebooks.viterbiEncodeMetalIfAvailable(
                    zChunks, bits: bits, tables: tables, predEdgeVals: predEdgeVals, maxChunksPerLaunch: 512
                )
            )
            let decodedMetal = try #require(
                LAMQCodebooks.trellisDecodeMetalIfAvailable(
                    multi.asType(.int32), bits: bits, edgeLUT: edgeLUT, maxChunksPerLaunch: 512
                )
            )
            let decodedCPU = Device.withDefaultDevice(.cpu) {
                LAMQCodebooks.trellisDecodeReference(multi.asType(.int32), bits: bits, edgeLUT: edgeLUT)
            }
            eval(single, multi, decodedMetal, decodedCPU)
            #expect(multi.asArray(UInt8.self) == single.asArray(UInt8.self))
            #expect(decodedMetal.asArray(Float.self).map(\.bitPattern) == decodedCPU.asArray(Float.self).map(\.bitPattern))
        }
    }

    private func deterministicChunks(count: Int, seed: UInt64) -> MLXArray {
        var state = seed ^ 0x9E37_79B9_7F4A_7C15
        var values = [Float](repeating: 0, count: count * 8)
        for idx in 0 ..< values.count {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= (z >> 31)
            let u1 = Double(z & 0xFFFF) / 65_535.0
            let u2 = Double((z >> 16) & 0xFFFF) / 65_535.0
            let u3 = Double((z >> 32) & 0xFFFF) / 65_535.0
            values[idx] = Float((u1 + u2 + u3 - 1.5) * 2.4)
        }
        return MLXArray(values, [count, 8])
    }
}

extension W40FastLAMQRtr4ConverterTests {
    @Test("CPU device and bits greater than 6 fall back cleanly without using Metal")
    func cpuAndHighBitWidthFallbackGuards() throws {
        let bits4Tables = LAMQCodebooks.trellisPredecessorTables(bits: 4)
        let lut4 = LAMQCodebooks.trellisEdgeLUT(method: "rtr", bits: 4, seed: 17)
        let pred4 = lut4.take(bits4Tables.predEdge.reshaped([-1])).reshaped([16, 16])
        let zSmall = deterministicChunks(count: 13, seed: 19)
        let cpuMetalEncode = Device.withDefaultDevice(.cpu) {
            LAMQCodebooks.viterbiEncodeMetalIfAvailable(zSmall, bits: 4, tables: bits4Tables, predEdgeVals: pred4)
        }
        #expect(cpuMetalEncode == nil)
        let cpuCodes = Device.withDefaultDevice(.cpu) {
            LAMQCodebooks.viterbiEncodeReference(zSmall, fanout: 16, tables: bits4Tables, predEdgeVals: pred4)
        }
        let cpuMetalDecode = Device.withDefaultDevice(.cpu) {
            LAMQCodebooks.trellisDecodeMetalIfAvailable(cpuCodes.asType(.int32), bits: 4, edgeLUT: lut4)
        }
        #expect(cpuMetalDecode == nil)

        let bits7Tables = LAMQCodebooks.trellisPredecessorTables(bits: 7)
        let lut7 = LAMQCodebooks.trellisEdgeLUT(method: "rtr", bits: 7, seed: 23)
        let pred7 = lut7.take(bits7Tables.predEdge.reshaped([-1])).reshaped([16, 128])
        #expect(LAMQCodebooks.viterbiEncodeMetalIfAvailable(zSmall, bits: 7, tables: bits7Tables, predEdgeVals: pred7) == nil)
        #expect(LAMQCodebooks.trellisDecodeMetalIfAvailable(cpuCodes.asType(.int32), bits: 7, edgeLUT: lut7) == nil)
        let entry7 = LAMQLayerEntry(
            shape: [4, 64], method: "rtr", bits: 7, groupSize: 64, rhtBlock: 64,
            seed: 23, hasBias: false, tier: "hot", importanceScore: 1.0
        )
        let w7 = deterministicChunks(count: 32, seed: 29).reshaped([4, 64])
        let encoded7 = try LAMQCodebooks.encodeLinear(base: "w7", weight: w7, entry: entry7)
        let decoded7 = try LAMQCodebooks.decodeLinear(
            codes: try #require(encoded7["w7.lamq_codes"]),
            scales: try #require(encoded7["w7.lamq_scales"]),
            entry: entry7,
            dtype: .float32
        )
        eval(decoded7)
        #expect(decoded7.shape == [4, 64])
        #expect(decoded7.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("decodeLinear(encodeLinear) roundtrip is finite with low MSE on synthetic, zero, extreme, and TinyModel weights")
    func encodeDecodeLinearRoundtripAndTinyModelParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let flatParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let downWeight = try #require(flatParams["model.layers.0.mlp.down_proj.weight"]).asType(.float32)
        let zeroWeight = MLXArray.zeros([16, 64], dtype: .float32)
        let extremeWeight = (deterministicChunks(count: 128, seed: 91).reshaped([16, 64]) * Float(500.0))
        let oddWeight = deterministicChunks(count: 257 * 8, seed: 73).reshaped([257, 64])

        let cases: [(weight: MLXArray, method: String, bits: Int, maxRelL2: Double)] = [
            (downWeight, "rtr", 4, 0.22),
            (downWeight, "rtr", 3, 0.32),
            (downWeight, "rtr", 2, 0.55),
            (downWeight, "ht", 4, 0.22),
            (oddWeight, "rtr", 4, 0.22),
            (extremeWeight, "rtr", 4, 0.22),
            (zeroWeight, "rtr", 4, 0.01),
        ]
        for testCase in cases {
            let entry = LAMQLayerEntry(
                shape: testCase.weight.shape,
                method: testCase.method,
                bits: testCase.bits,
                groupSize: 64,
                rhtBlock: 64,
                seed: 42,
                hasBias: false,
                tier: "hot",
                importanceScore: 1.0
            )
            let packed = try LAMQCodebooks.encodeLinear(base: "layer", weight: testCase.weight, entry: entry)
            let codes = try #require(packed["layer.lamq_codes"])
            let scales = try #require(packed["layer.lamq_scales"])
            let decoded = try LAMQCodebooks.decodeLinear(codes: codes, scales: scales, entry: entry, dtype: .float32)
            eval(decoded)
            #expect(decoded.shape == testCase.weight.shape)
            #expect(decoded.asArray(Float.self).allSatisfy { $0.isFinite })
            let origNorm = sqrt(sum(square(testCase.weight)))
            let diffNorm = sqrt(sum(square(testCase.weight - decoded)))
            eval(origNorm, diffNorm)
            let denom = Double(origNorm.item(Float.self))
            let err = denom > 1e-6 ? Double(diffNorm.item(Float.self)) / denom : Double(diffNorm.item(Float.self))
            #expect(err.isFinite && err < testCase.maxRelL2, "\(testCase.method)\(testCase.bits) err=\(err)")
        }
    }
}

extension W40FastLAMQRtr4ConverterTests {
    @Test("TinyModel qwen3Small down_proj rotated chunks match bit-for-bit between Metal Viterbi and CPU reference")
    func tinyModelDownProjMetalMatchesCPUBitForBit() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let flatParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let downWeight = try #require(flatParams["model.layers.0.mlp.down_proj.weight"]).asType(.float32)
        let signs = LAMQCodebooks.rhtSigns(length: downWeight.dim(-1), seed: 42)
        let rotated = MACaQFusedKernels.blockHadamard(downWeight, scaleVector: signs, blockSize: 64, isInverse: false)
        let flat = rotated.reshaped([downWeight.dim(0), downWeight.dim(1) / 64, 64])
        let scales = clip(sqrt(mean(square(flat), axis: -1, keepDims: true)), min: Float(1e-6), max: Float(Float16.greatestFiniteMagnitude)).asType(.float16)
        let zChunks = (flat / scales.asType(.float32)).reshaped([-1, 8])
        let tables = LAMQCodebooks.trellisPredecessorTables(bits: 4)
        let edgeLUT = LAMQCodebooks.trellisEdgeLUT(method: "rtr", bits: 4, seed: 42)
        let predEdgeVals = edgeLUT.take(tables.predEdge.reshaped([-1])).reshaped([16, 16])
        eval(zChunks, tables.predState, tables.predCode, predEdgeVals)
        let metal = try #require(
            LAMQCodebooks.viterbiEncodeMetalIfAvailable(zChunks, bits: 4, tables: tables, predEdgeVals: predEdgeVals)
        )
        let cpuRef = Device.withDefaultDevice(.cpu) {
            LAMQCodebooks.viterbiEncodeChunk(zChunks, fanout: 16, tables: tables, predEdgeVals: predEdgeVals)
        }
        eval(metal, cpuRef)
        #expect(metal.asArray(UInt8.self) == cpuRef.asArray(UInt8.self))
    }

    @Test("NativeKernelStatusRegistry records basalt_lamq_viterbi_encode and decode hits with uses64BitOffsets on GPU")
    func nativeKernelStatusRegistryRecordsHits() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let before = NativeKernelStatusRegistry.shared.snapshot()
        let beforeEncode = before.kernels.first { $0.name == LAMQCodebooks.metalViterbiKernelName }?.hitCount ?? 0
        let beforeDecode = before.kernels.first { $0.name == LAMQCodebooks.metalTrellisDecodeKernelName }?.hitCount ?? 0

        let weight = deterministicChunks(count: 256, seed: 313).reshaped([32, 64])
        let entry = LAMQLayerEntry(
            shape: [32, 64], method: "rtr", bits: 4, groupSize: 64, rhtBlock: 64,
            seed: 313, hasBias: false, tier: "hot", importanceScore: 1.0
        )
        let encoded = try LAMQCodebooks.encodeLinear(base: "reg", weight: weight, entry: entry)
        let decoded = try LAMQCodebooks.decodeLinear(
            codes: try #require(encoded["reg.lamq_codes"]),
            scales: try #require(encoded["reg.lamq_scales"]),
            entry: entry,
            dtype: .float32
        )
        eval(decoded)

        let after = NativeKernelStatusRegistry.shared.snapshot()
        let encodeEntry = try #require(after.kernels.first { $0.name == LAMQCodebooks.metalViterbiKernelName })
        #expect(encodeEntry.hitCount > beforeEncode)
        #expect(encodeEntry.category == "lamq")
        #expect(encodeEntry.uses64BitOffsets)
        #expect(encodeEntry.state == .loaded)

        let decodeEntry = try #require(after.kernels.first { $0.name == LAMQCodebooks.metalTrellisDecodeKernelName })
        #expect(decodeEntry.hitCount > beforeDecode)
        #expect(decodeEntry.category == "lamq")
        #expect(decodeEntry.uses64BitOffsets)
        #expect(decodeEntry.state == .loaded)
    }
}
