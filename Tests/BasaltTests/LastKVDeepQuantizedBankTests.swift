import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LastKVDeepQuantBudgetCore")
struct LastKVDeepQuantBudgetCoreTests {
    private static let mib: Int64 = 1 << 20
    private static let limit500MiB = ByteCount(500 * (1 << 20))

    static func make8BConfig(chunkSize: Int) throws -> LastKVConfiguration {
        let raw: [String: Any] = [
            "model_type": LastKVConfiguration.modelType,
            "architectures": [LastKVConfiguration.architecture],
            "akv254_kv_mode": "reusekv",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_hidden_layers": 32,
            "max_position_embeddings": 262_144,
            "chunk_size": chunkSize,
            "v_gap": 95,
            "vocab_size": 128_256
        ]
        return try JSONDecoder().decode(
            LastKVConfiguration.self,
            from: JSONSerialization.data(withJSONObject: raw)
        )
    }

    @Test("8B 32-layer 256K Marin checkpoint (chunkSize 1024) stays below 500 MiB live and deep at 4-bit while separating live, reserved, and workspace bytes")
    func marin8B256KChunk1024DropsBelow500MiB() throws {
        let config = try Self.make8BConfig(chunkSize: 1024)
        let q4 = try LastKVDeepQuantBudgetCore(config, bits: 4, groupSize: 64)
        let q8 = try LastKVDeepQuantBudgetCore(config, bits: 8, groupSize: 64)
        let bf16Plan = LastKVChunkPlanCore(config)

        let fp4 = try q4.footprint(seenTokens: 262_144)
        let fp8 = try q8.footprint(seenTokens: 262_144)
        let fpBF16 = try bf16Plan.footprint(seenTokens: 262_144)

        #expect(q4.fullPrecisionBytesPerRow == 4_096 && q4.deepPackedBytesPerRow == 1_024)
        #expect(q4.deepGroupParamBytesPerRow == 128 && q4.deepQuantizedBytesPerRow == 1_152)
        #expect(q8.deepQuantizedBytesPerRow == 2_176)
        #expect(try q4.spec.packedWords(forHeadDim: 128) == 16)
        #expect(try q4.spec.groupCount(forHeadDim: 128) == 2)
        #expect(try q8.spec.packedWords(forHeadDim: 128) == 32)
        #expect(try q8.spec.groupCount(forHeadDim: 128) == 2)

        #expect(fp4.deepLiveBytes == ByteCount(288 * Self.mib))
        #expect(fp4.ringPreviousLiveBytes == ByteCount(128 * Self.mib) && fp4.ringCurrentLiveBytes == .zero)
        #expect(fp4.liveTotalBytes == ByteCount(416 * Self.mib))
        #expect(fp4.deepLiveBytes < Self.limit500MiB && fp4.liveTotalBytes < Self.limit500MiB)
        #expect(fp4.livePeakWorkingBytes < Self.limit500MiB)

        #expect(fp4.deepReservedBytes == ByteCount(288 * Self.mib) && fp4.ringReservedBytes == ByteCount(256 * Self.mib))
        #expect(fp4.reservedTotalBytes == ByteCount(544 * Self.mib))
        #expect(fp4.chunkQuantizeWorkspaceBytes == ByteCount(1_179_648))
        #expect(fp4.chunkDequantizeWorkspaceBytes == ByteCount(4 * Self.mib))
        #expect(fp4.transientWorkspaceBytes == ByteCount(5_373_952))
        #expect(fp4.fullDequantizeWorkspaceBytes == ByteCount(1024 * Self.mib))

        #expect(fp8.deepLiveBytes == ByteCount(544 * Self.mib) && fp8.liveTotalBytes == ByteCount(672 * Self.mib))
        #expect(fp8.reservedTotalBytes == ByteCount(800 * Self.mib))

        #expect(fp4.bf16DeepLiveBytes == ByteCount(1024 * Self.mib))
        #expect(fp4.bf16LiveTotalBytes == fpBF16.noAliasBytes && fp4.bf16ReservedTotalBytes == fpBF16.reservedBytes)
        #expect(fp4.deepCompressionRatio > 3.55 && fp4.deepCompressionRatio < 3.56)
        #expect(fp8.deepCompressionRatio > 1.88 && fp8.deepCompressionRatio < 1.89)
    }

    @Test("8B 32-layer 256K chunkSize 2048 drops shared 4-bit deep bank to 288 MiB (< 500 MiB) with exact ring, reserved, and workspace separation")
    func eightB256KChunk2048DeepBankBelow500MiB() throws {
        let config = try Self.make8BConfig(chunkSize: 2048)
        let fp32 = try LastKVDeepQuantBudgetCore(config, bits: 4, groupSize: 32).footprint(seenTokens: 262_144)
        let fp64 = try LastKVDeepQuantBudgetCore(config, bits: 4, groupSize: 64).footprint(seenTokens: 262_144)
        let fp128 = try LastKVDeepQuantBudgetCore(config, bits: 4, groupSize: 128).footprint(seenTokens: 262_144)
        let fp8 = try LastKVDeepQuantBudgetCore(config, bits: 8, groupSize: 64).footprint(seenTokens: 262_144)

        #expect(fp32.deepLiveBytes == ByteCount(320 * Self.mib) && fp32.deepLiveBytes < Self.limit500MiB)
        #expect(fp64.deepLiveBytes == ByteCount(288 * Self.mib) && fp64.deepLiveBytes < Self.limit500MiB)
        #expect(fp128.deepLiveBytes == ByteCount(272 * Self.mib) && fp128.deepLiveBytes < Self.limit500MiB)

        #expect(fp64.ringPreviousLiveBytes == ByteCount(256 * Self.mib) && fp64.ringCurrentLiveBytes == .zero)
        #expect(fp64.liveTotalBytes == ByteCount(544 * Self.mib))
        #expect(fp64.ringReservedBytes == ByteCount(512 * Self.mib) && fp64.reservedTotalBytes == ByteCount(800 * Self.mib))
        #expect(fp64.chunkQuantizeWorkspaceBytes == ByteCount(2_359_296))
        #expect(fp64.chunkDequantizeWorkspaceBytes == ByteCount(8 * Self.mib))
        #expect(fp64.transientWorkspaceBytes == ByteCount(10_747_904))
        #expect(fp64.reservedPeakWorkingBytes == ByteCount(800 * Self.mib + 10_747_904))

        #expect(fp8.deepLiveBytes == ByteCount(544 * Self.mib) && fp8.liveTotalBytes == ByteCount(800 * Self.mib))
        #expect(fp8.reservedTotalBytes == ByteCount(1056 * Self.mib))
        #expect(fp64.bf16DeepLiveBytes == ByteCount(1024 * Self.mib))
        #expect(fp64.bf16LiveTotalBytes == ByteCount(1280 * Self.mib))
        #expect(fp64.bf16ReservedTotalBytes == ByteCount(1536 * Self.mib))
        #expect(fp64.liveSavingsBytes == ByteCount(736 * Self.mib))
        #expect(fp64.reservedSavingsBytes == ByteCount(736 * Self.mib))
    }

    @Test("Mid-chunk offsets, explicit deep capacity overrides, maxTokens capacity search, and Codable round-trip are exact")
    func midChunkOverridesAndMaxTokens() throws {
        let config = try Self.make8BConfig(chunkSize: 1024)
        let core = try LastKVDeepQuantBudgetCore(config, bits: 4, groupSize: 64)

        let zero = try core.footprint(seenTokens: 0)
        #expect(zero.deepTokens == 0 && zero.deepReservedTokens == 0)
        #expect(zero.liveTotalBytes == .zero && zero.transientWorkspaceBytes == .zero)
        #expect(zero.reservedTotalBytes == ByteCount(256 * Self.mib))

        let mid = try core.footprint(seenTokens: 2049)
        #expect(mid.deepTokens == 2048 && mid.deepReservedTokens == 3072)
        #expect(mid.previousTokens == 1024 && mid.currentTokens == 1)
        #expect(mid.deepReservedBytes > mid.deepLiveBytes && mid.reservedTotalBytes > mid.liveTotalBytes)

        let overAllocated = try core.footprint(seenTokens: 2048, deepCapacityTokens: 8192)
        #expect(overAllocated.deepTokens == 2048 && overAllocated.deepReservedTokens == 8192)
        let expectedReserved8192 = try core.deepBankBytes(tokens: 8192)
        let expectedLive2048 = try core.deepBankBytes(tokens: 2048)
        #expect(overAllocated.deepReservedBytes == expectedReserved8192)
        #expect(overAllocated.deepLiveBytes == expectedLive2048)

        let exact256K = try core.footprint(seenTokens: 262_144).reservedTotalBytes
        #expect(core.maxTokens(fitting: ByteCount(core.twoChunkRingReservedBytes)) == .zero)
        #expect(core.maxTokens(fitting: exact256K - 1) == TokenCount(262_143))
        #expect(core.maxTokens(fitting: exact256K) == TokenCount(262_144))
        #expect(core.maxTokens(fitting: ByteCount(.max)) == TokenCount(262_144))

        let encoded = try JSONEncoder().encode(mid)
        let decoded = try JSONDecoder().decode(LastKVDeepQuantBudgetCore.Footprint.self, from: encoded)
        #expect(decoded == mid)
    }

    @Test("Budget core rejects invalid bits, invalid groupSize, unaligned headDim, and out-of-range offsets")
    func rejectsInvalidParameters() throws {
        let config = try Self.make8BConfig(chunkSize: 1024)
        for badBits in [-4, 0, 1, 2, 3, 5, 6, 7, 16, 32] {
            #expect(throws: BasaltError.self) {
                _ = try LastKVDeepQuantBudgetCore(config, bits: badBits, groupSize: 64)
            }
        }
        for badGroup in [-64, 0, 16, 48, 96, 256] {
            #expect(throws: BasaltError.self) {
                _ = try LastKVDeepQuantBudgetCore(config, bits: 4, groupSize: badGroup)
            }
        }
        for (dim, group) in [(96, 64), (64, 128), (100, 32), (16, 32)] {
            let geom = try LastKVDeepQuantBudgetCore.Geometry(
                numHiddenLayers: 4, numKeyValueHeads: 2, headDim: dim, chunkSize: 16, maxPositionEmbeddings: 256
            )
            let spec = try LastKVDeepQuantSpec(bits: 4, groupSize: group)
            #expect(throws: BasaltError.self) { _ = try LastKVDeepQuantBudgetCore(geometry: geom, spec: spec) }
        }
        #expect(throws: BasaltError.self) {
            _ = try LastKVDeepQuantBudgetCore.Geometry(
                numHiddenLayers: 0, numKeyValueHeads: 2, headDim: 64, chunkSize: 16, maxPositionEmbeddings: 64
            )
        }
        let valid = try LastKVDeepQuantBudgetCore(config, bits: 4, groupSize: 64)
        #expect(throws: BasaltError.self) { _ = try valid.footprint(seenTokens: -1) }
        #expect(throws: BasaltError.self) { _ = try valid.footprint(seenTokens: 262_145) }
        #expect(throws: BasaltError.self) { _ = try valid.footprint(seenTokens: 2048, deepCapacityTokens: 1024) }
        #expect(throws: BasaltError.self) { _ = try valid.deepBankBytes(tokens: -1) }
    }
}

@Suite("LastKVDeepQuantizedBank", .serialized)
struct LastKVDeepQuantizedBankTests {
    private static func makeChunk(
        shape: [Int],
        chunkIndex: Int,
        isValue: Bool,
        dtype: DType
    ) -> MLXArray {
        let (batch, kvHeads, chunkSize, headDim) = (shape[0], shape[1], shape[2], shape[3])
        var values: [Float] = []
        values.reserveCapacity(batch * kvHeads * chunkSize * headDim)
        let phaseBase = isValue ? 1.37 : 0.41
        for b in 0 ..< batch {
            for h in 0 ..< kvHeads {
                let headScale = 0.75 + 0.22 * Double((h + b) % 5)
                for t in 0 ..< chunkSize {
                    let pos = Double(chunkIndex * chunkSize + t)
                    for d in 0 ..< headDim {
                        let angle1 = pos * 0.29 + Double(d) * 0.17 + Double(h) * 0.53 + phaseBase
                        let angle2 = pos * 0.11 - Double(d) * 0.31 + Double(b) * 0.71
                        let sample = headScale * (Foundation.sin(angle1) + 0.45 * Foundation.cos(angle2))
                        values.append(Float(sample))
                    }
                }
            }
        }
        return MLXArray(values, shape).asType(dtype)
    }

    private static func errorStats(reference: MLXArray, candidate: MLXArray) -> (snrDB: Double, maxAbs: Double, rmse: Double) {
        let ref = reference.asType(.float32).asArray(Float.self)
        let cand = candidate.asType(.float32).asArray(Float.self)
        var sigPower = 0.0
        var errPower = 0.0
        var maxAbs = 0.0
        for index in ref.indices {
            let r = Double(ref[index])
            let diff = r - Double(cand[index])
            sigPower += r * r
            errPower += diff * diff
            let mag = Swift.abs(diff)
            if mag > maxAbs { maxAbs = mag }
        }
        let rmse = (errPower / Double(Swift.max(1, ref.count))).squareRoot()
        let snrDB = errPower == 0 ? 120.0 : 10.0 * Foundation.log10(sigPower / errPower)
        return (snrDB: snrDB, maxAbs: maxAbs, rmse: rmse)
    }

    private static func assertQuality(bits: Int, reference: MLXArray, candidate: MLXArray) {
        let stats = errorStats(reference: reference, candidate: candidate)
        if bits == 4 {
            #expect(stats.snrDB > 16.0 && stats.maxAbs < 0.25 && stats.rmse < 0.15)
        } else {
            #expect(stats.snrDB > 34.0 && stats.maxAbs < 0.04 && stats.rmse < 0.02)
        }
    }

    private static func equalArrays(_ lhs: MLXArray, _ rhs: MLXArray) -> Bool {
        lhs.shape == rhs.shape && lhs.dtype == rhs.dtype && all(lhs .== rhs).item(Bool.self)
    }

    @Test(
        "Multi-chunk append, slice, and byte accounting match LastKVDeepQuantBudgetCore exactly across 4-bit and 8-bit modes",
        arguments: [(4, 32, DType.bfloat16), (4, 64, DType.float16), (4, 128, DType.float32), (8, 64, DType.float16), (8, 128, DType.bfloat16)]
    )
    func multiChunkAppendByteParityAndSNR(bits: Int, groupSize: Int, dtype: DType) throws {
        let (kvHeads, headDim, chunkSize) = (4, 128, 8)
        let geom = try LastKVDeepQuantBudgetCore.Geometry(
            numHiddenLayers: 4, numKeyValueHeads: kvHeads, headDim: headDim, chunkSize: chunkSize, maxPositionEmbeddings: 64
        )
        let budget = try LastKVDeepQuantBudgetCore(geometry: geom, spec: LastKVDeepQuantSpec(bits: bits, groupSize: groupSize))
        let bank = try LastKVDeepQuantizedBank(
            bits: bits, groupSize: groupSize, chunkSize: chunkSize, headDim: headDim, capacityStepChunks: 2
        )

        #expect(bank.isEmpty && bank.liveByteCount == .zero && bank.reservedByteCount == .zero)
        #expect(try bank.olderDeepDequantized() == nil)
        #expect(try bank.previousDeepDequantized() == nil)

        var rawKeys: [MLXArray] = []
        var rawValues: [MLXArray] = []
        for idx in 0 ..< 3 {
            let k = Self.makeChunk(shape: [1, kvHeads, chunkSize, headDim], chunkIndex: idx, isValue: false, dtype: dtype)
            let v = Self.makeChunk(shape: [1, kvHeads, chunkSize, headDim], chunkIndex: idx, isValue: true, dtype: dtype)
            rawKeys.append(k)
            rawValues.append(v)
            try bank.appendChunk(keys: k, values: v)
        }
        eval(bank.innerState())

        #expect(bank.tokenCount == 24 && bank.committedChunkCount == 3 && bank.capacityTokens == 32)
        let expected = try budget.footprint(seenTokens: 24, deepCapacityTokens: bank.capacityTokens)
        #expect(bank.liveByteCount == expected.deepLiveBytes && bank.reservedByteCount == expected.deepReservedBytes)

        let qSlice = try bank.quantizedSlice(range: 4 ..< 16)
        let expectedWords = try budget.spec.packedWords(forHeadDim: headDim)
        let expectedGroups = try budget.spec.groupCount(forHeadDim: headDim)
        #expect(qSlice.keys.tokenCount == 12 && qSlice.keys.codes.shape == [1, kvHeads, 12, expectedWords])
        #expect(qSlice.keys.codes.dtype == .uint32 && qSlice.keys.scales.shape == [1, kvHeads, 12, expectedGroups])
        let expectedSliceBytes = try budget.deepBankBytes(tokens: 12)
        #expect(ByteCount(qSlice.keys.nbytes + qSlice.values.nbytes) == expectedSliceBytes)

        let fullDec = try bank.dequantizedSlice(range: 0 ..< 24, dtype: .float32)
        Self.assertQuality(bits: bits, reference: concatenated(rawKeys, axis: 2), candidate: fullDec.keys)
        Self.assertQuality(bits: bits, reference: concatenated(rawValues, axis: 2), candidate: fullDec.values)

        let older = try #require(try bank.olderDeepDequantized(dtype: .float32))
        let previous = try #require(try bank.previousDeepDequantized(dtype: .float32))
        let midCross = try bank.dequantizedSlice(range: 5 ..< 19, dtype: .bfloat16)
        let emptySlice = try bank.dequantizedSlice(range: 12 ..< 12, dtype: .float16)
        #expect(Self.equalArrays(older.keys, fullDec.keys[0..., 0..., 0 ..< 16, 0...]))
        #expect(Self.equalArrays(previous.values, fullDec.values[0..., 0..., 16 ..< 24, 0...]))
        #expect(midCross.keys.shape == [1, kvHeads, 14, headDim] && midCross.keys.dtype == .bfloat16)
        #expect(emptySlice.keys.shape == [1, kvHeads, 0, headDim] && emptySlice.keys.dtype == .float16)
    }

    @Test("8-bit quantization achieves strictly higher SNR and lower error than 4-bit on identical chunks and zero chunks decode exactly")
    func eightBitStrictlyBeatsFourBitAndZeroExact() throws {
        let bank4 = try LastKVDeepQuantizedBank(bits: 4, groupSize: 64, chunkSize: 8, headDim: 128)
        let bank8 = try LastKVDeepQuantizedBank(bits: 8, groupSize: 64, chunkSize: 8, headDim: 128)
        let configBank = try LastKVDeepQuantizedBank(
            configuration: try LastKVDeepQuantBudgetCoreTests.make8BConfig(chunkSize: 8),
            bits: 4,
            groupSize: 64
        )

        let k = Self.makeChunk(shape: [1, 4, 8, 128], chunkIndex: 0, isValue: false, dtype: .float16)
        let v = Self.makeChunk(shape: [1, 4, 8, 128], chunkIndex: 0, isValue: true, dtype: .float16)
        try bank4.appendChunk(keys: k, values: v)
        try bank8.appendChunk(keys: k, values: v)

        let dec4 = try bank4.dequantizedSlice(range: 0 ..< 8, dtype: .float32)
        let dec8 = try bank8.dequantizedSlice(range: 0 ..< 8, dtype: .float32)
        let stats4 = Self.errorStats(reference: k, candidate: dec4.keys)
        let stats8 = Self.errorStats(reference: k, candidate: dec8.keys)
        #expect(stats8.snrDB > stats4.snrDB + 12.0)
        #expect(stats8.rmse < stats4.rmse * 0.25)
        #expect(stats8.maxAbs < stats4.maxAbs * 0.25)

        let zerosF16 = MLXArray.zeros([1, 4, 8, 128], dtype: .float16)
        try bank4.appendChunk(keys: zerosF16, values: zerosF16)
        let zeroDecF16 = try bank4.dequantizedSlice(range: 8 ..< 16, dtype: .float32)
        #expect(Self.equalArrays(zeroDecF16.keys, MLXArray.zeros([1, 4, 8, 128], dtype: .float32)))

        let zerosBF16 = MLXArray.zeros([1, 8, 8, 128], dtype: .bfloat16)
        try configBank.appendChunk(keys: zerosBF16, values: zerosBF16)
        let zeroDecBF16 = try configBank.dequantizedSlice(range: 0 ..< 8)
        #expect(zeroDecBF16.keys.dtype == .bfloat16 && Self.equalArrays(zeroDecBF16.values, zerosBF16))
    }
}

extension LastKVDeepQuantizedBankTests {
    @Test("Exact trim(to:) rollback supports chunk-boundary, mid-chunk, compact, full reset, and speculative re-append")
    func exactTrimRollbackAndReappend() throws {
        let bank = try LastKVDeepQuantizedBank(bits: 4, groupSize: 64, chunkSize: 8, headDim: 64, capacityStepChunks: 4)
        bank.compact()
        #expect(bank.isEmpty && bank.capacityTokens == 0)

        for idx in 0 ..< 3 {
            let k = Self.makeChunk(shape: [1, 2, 8, 64], chunkIndex: idx, isValue: false, dtype: .float16)
            let v = Self.makeChunk(shape: [1, 2, 8, 64], chunkIndex: idx, isValue: true, dtype: .float16)
            try bank.appendChunk(keys: k, values: v)
        }
        let baseline = try bank.dequantizedSlice(range: 0 ..< 24, dtype: .float32)
        let initialReserved = bank.reservedByteCount
        #expect(bank.tokenCount == 24 && bank.capacityTokens == 32)

        #expect(try bank.trim(to: 24) == 0)
        #expect(try bank.trim(to: 19) == 5)
        #expect(bank.tokenCount == 19 && bank.capacityTokens == 32 && bank.reservedByteCount == initialReserved)
        let trimmed19 = try bank.dequantizedSlice(range: 0 ..< 19, dtype: .float32)
        #expect(Self.equalArrays(trimmed19.keys, baseline.keys[0..., 0..., 0 ..< 19, 0...]))
        #expect(Self.equalArrays(trimmed19.values, baseline.values[0..., 0..., 0 ..< 19, 0...]))
        #expect(throws: BasaltError.self) { _ = try bank.dequantizedSlice(range: 0 ..< 20) }

        #expect(try bank.trim(to: 16, compact: true) == 3)
        #expect(bank.tokenCount == 16 && bank.capacityTokens == 16 && bank.liveByteCount == bank.reservedByteCount)
        let trimmed16 = try bank.dequantizedSlice(range: 0 ..< 16, dtype: .float32)
        #expect(Self.equalArrays(trimmed16.keys, baseline.keys[0..., 0..., 0 ..< 16, 0...]))

        let replacementK = Self.makeChunk(shape: [1, 2, 8, 64], chunkIndex: 99, isValue: false, dtype: .float16)
        let replacementV = Self.makeChunk(shape: [1, 2, 8, 64], chunkIndex: 99, isValue: true, dtype: .float16)
        try bank.appendChunk(keys: replacementK, values: replacementV)
        #expect(bank.tokenCount == 24 && bank.capacityTokens == 32)
        bank.compact()
        #expect(bank.capacityTokens == 24 && bank.liveByteCount == bank.reservedByteCount)
        let prefixAfter = try bank.dequantizedSlice(range: 0 ..< 16, dtype: .float32)
        let tailAfter = try bank.dequantizedSlice(range: 16 ..< 24, dtype: .float32)
        #expect(Self.equalArrays(prefixAfter.keys, baseline.keys[0..., 0..., 0 ..< 16, 0...]))
        #expect(!Self.equalArrays(tailAfter.keys, baseline.keys[0..., 0..., 16 ..< 24, 0...]))
        #expect(Self.errorStats(reference: replacementK, candidate: tailAfter.keys).snrDB > 16.0)

        #expect(try bank.trim(to: 0) == 24)
        #expect(bank.isEmpty && bank.capacityTokens == 0 && bank.liveByteCount == .zero && bank.reservedByteCount == .zero)
        #expect(bank.innerState().isEmpty)
    }

    @Test("Independent copy isolation, beam reorder, and asymmetric K/V headDims behave deterministically")
    func copyIsolationBeamReorderAndAsymmetricKV() throws {
        let bank = try LastKVDeepQuantizedBank(bits: 8, groupSize: 32, chunkSize: 4, capacityStepChunks: 2)
        let k0 = Self.makeChunk(shape: [3, 2, 4, 64], chunkIndex: 0, isValue: false, dtype: .float16)
        let v0 = Self.makeChunk(shape: [3, 2, 4, 32], chunkIndex: 0, isValue: true, dtype: .float16)
        let k1 = Self.makeChunk(shape: [3, 2, 4, 64], chunkIndex: 1, isValue: false, dtype: .float16)
        let v1 = Self.makeChunk(shape: [3, 2, 4, 32], chunkIndex: 1, isValue: true, dtype: .float16)
        try bank.appendChunk(keys: k0, values: v0)
        try bank.appendChunk(keys: k1, values: v1)

        let cloned = bank.copy()
        let beforeClone = try cloned.dequantizedSlice(range: 0 ..< 8, dtype: .float32)
        #expect(cloned.tokenCount == 8 && cloned.capacityTokens == 8)
        #expect(beforeClone.keys.shape == [3, 2, 8, 64] && beforeClone.values.shape == [3, 2, 8, 32])

        let beams = MLXArray([Int32(2), Int32(0), Int32(2)])
        try bank.reorder(beamIndices: beams)
        let reordered = try bank.dequantizedSlice(range: 0 ..< 8, dtype: .float32)
        #expect(Self.equalArrays(reordered.keys, beforeClone.keys.take(beams, axis: 0)))
        #expect(Self.equalArrays(reordered.values, beforeClone.values.take(beams, axis: 0)))

        #expect(try bank.trim(to: 4) == 4)
        let afterClone = try cloned.dequantizedSlice(range: 0 ..< 8, dtype: .float32)
        #expect(cloned.tokenCount == 8 && Self.equalArrays(afterClone.keys, beforeClone.keys))
        #expect(Self.equalArrays(afterClone.values, beforeClone.values))

        let badBeams = [
            MLXArray([Int32(-1)]), MLXArray([Int32(3)]), MLXArray([Float(0.0)]),
            MLXArray.zeros([0], dtype: .int32), MLXArray.zeros([1, 1], dtype: .int32)
        ]
        for bad in badBeams {
            #expect(throws: BasaltError.self) { try bank.reorder(beamIndices: bad) }
            #expect(bank.tokenCount == 4)
        }
    }

    @Test("Initialization rejects invalid bits, groupSize, chunkSize, capacityStepChunks, and unaligned headDim")
    func initRejectsInvalidBitsGroupAndHeadDim() throws {
        for badBits in [-4, 0, 2, 3, 6, 16] {
            #expect(throws: BasaltError.self) {
                _ = try LastKVDeepQuantizedBank(bits: badBits, groupSize: 64, chunkSize: 4)
            }
        }
        for badGroup in [0, 16, 48, 256] {
            #expect(throws: BasaltError.self) {
                _ = try LastKVDeepQuantizedBank(bits: 4, groupSize: badGroup, chunkSize: 4)
            }
        }
        #expect(throws: BasaltError.self) { _ = try LastKVDeepQuantizedBank(bits: 4, groupSize: 64, chunkSize: 0) }
        #expect(throws: BasaltError.self) { _ = try LastKVDeepQuantizedBank(bits: 4, groupSize: 64, chunkSize: 4, headDim: 96) }
        #expect(throws: BasaltError.self) { _ = try LastKVDeepQuantizedBank(bits: 4, groupSize: 128, chunkSize: 4, headDim: 64) }
        #expect(throws: BasaltError.self) { _ = try LastKVDeepQuantizedBank(bits: 4, groupSize: 64, chunkSize: 4, capacityStepChunks: 0) }
    }

    @Test("Runtime validation rejects malformed chunks, unsupported dtypes, and out-of-range slices/trims atomically")
    func runtimeRejectsInvalidChunkDTypeAndRanges() throws {
        let bank = try LastKVDeepQuantizedBank(bits: 4, groupSize: 64, chunkSize: 4, headDim: 128)
        #expect(throws: BasaltError.self) { _ = try bank.dequantizedSlice(range: 0 ..< 0) }
        #expect(throws: BasaltError.self) { _ = try bank.quantizedSlice(range: 0 ..< 0) }
        #expect(throws: BasaltError.self) { _ = try bank.olderDeepDequantized(dtype: .int32) }
        #expect(throws: BasaltError.self) { _ = try bank.previousDeepDequantized(dtype: .complex64) }

        let goodK = Self.makeChunk(shape: [1, 2, 4, 128], chunkIndex: 0, isValue: false, dtype: .float16)
        let goodV = Self.makeChunk(shape: [1, 2, 4, 128], chunkIndex: 0, isValue: true, dtype: .float16)
        let badInputs: [(MLXArray, MLXArray)] = [
            (MLXArray.zeros([1, 2, 4, 96], dtype: .float16), MLXArray.zeros([1, 2, 4, 96], dtype: .float16)),
            (MLXArray.zeros([1, 2, 3, 128], dtype: .float16), MLXArray.zeros([1, 2, 3, 128], dtype: .float16)),
            (MLXArray.zeros([2, 4, 128], dtype: .float16), goodV),
            (MLXArray.zeros([1, 2, 4, 128], dtype: .int32), MLXArray.zeros([1, 2, 4, 128], dtype: .int32)),
            (MLXArray.zeros([1, 2, 4, 128], dtype: .float64, stream: .cpu), MLXArray.zeros([1, 2, 4, 128], dtype: .float64, stream: .cpu)),
            (goodK, goodV.asType(.bfloat16))
        ]
        for (k, v) in badInputs {
            #expect(throws: BasaltError.self) { try bank.appendChunk(keys: k, values: v) }
            #expect(bank.isEmpty)
        }

        try bank.appendChunk(keys: goodK, values: goodV)
        let before = try bank.dequantizedSlice(range: 0 ..< 4, dtype: .float32)

        #expect(throws: BasaltError.self) { try bank.appendChunk(keys: goodK.asType(.bfloat16), values: goodV.asType(.bfloat16)) }
        #expect(throws: BasaltError.self) { try bank.appendChunk(keys: MLXArray.zeros([1, 3, 4, 128], dtype: .float16), values: MLXArray.zeros([1, 3, 4, 128], dtype: .float16)) }
        #expect(throws: BasaltError.self) { _ = try bank.trim(to: -1) }
        #expect(throws: BasaltError.self) { _ = try bank.trim(to: 5) }
        #expect(throws: BasaltError.self) { _ = try bank.dequantizedSlice(range: 0 ..< 5) }
        #expect(throws: BasaltError.self) { _ = try bank.dequantizedSlice(range: 0 ..< 4, dtype: .float64) }
        #expect(throws: BasaltError.self) { _ = try bank.dequantizedSlice(range: 0 ..< 4, dtype: .complex64) }
        #expect(throws: BasaltError.self) { _ = try bank.dequantizedSlice(range: 0 ..< 4, dtype: .int32) }

        let after = try bank.dequantizedSlice(range: 0 ..< 4, dtype: .float32)
        #expect(bank.tokenCount == 4 && Self.equalArrays(before.keys, after.keys) && Self.equalArrays(before.values, after.values))
    }

    @Test("Codable decoders reject zero groupSize, zero chunkSize, and tampered derived byte rows before division")
    func codableRejectsZeroDivisorsAndTamperedDerivedFields() throws {
        let decoder = JSONDecoder()
        let badSpec = Data(#"{"bits":4,"groupSize":0}"#.utf8)
        #expect(throws: DecodingError.self) { _ = try decoder.decode(LastKVDeepQuantSpec.self, from: badSpec) }
        let badGeom = Data(#"{"numHiddenLayers":32,"numKeyValueHeads":8,"headDim":128,"chunkSize":0,"maxPositionEmbeddings":262144}"#.utf8)
        #expect(throws: DecodingError.self) { _ = try decoder.decode(LastKVDeepQuantBudgetCore.Geometry.self, from: badGeom) }
        let valid = try LastKVDeepQuantBudgetCore(try LastKVDeepQuantBudgetCoreTests.make8BConfig(chunkSize: 1024))
        let encoded = try JSONEncoder().encode(valid)
        #expect(try decoder.decode(LastKVDeepQuantBudgetCore.self, from: encoded) == valid)
        var tampered = try #require(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        tampered["deepQuantizedBytesPerRow"] = 0
        let tamperedData = try JSONSerialization.data(withJSONObject: tampered)
        #expect(throws: DecodingError.self) { _ = try decoder.decode(LastKVDeepQuantBudgetCore.self, from: tamperedData) }
    }
}
