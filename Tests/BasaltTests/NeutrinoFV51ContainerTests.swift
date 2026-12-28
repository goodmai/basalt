import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("Neutrino-2 FV51MAC1 container framing, validation, and fail-closed parser tests (#1783)")
struct NeutrinoFV51ContainerTests {
    private static func makeSyntheticLUT() -> [Int8] {
        (0 ..< (NeutrinoFV51Constants.trellisLUTEntries * NeutrinoFV51Constants.trellisVectorDim)).map { idx in
            Int8(((idx * 37 + 13) % 255) - 127)
        }
    }

    private static func encodeLittleEndian<T: FixedWidthInteger>(_ values: [T]) -> Data {
        var data = Data(capacity: values.count * MemoryLayout<T>.stride)
        for value in values {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func makeRawContainer(json: String, tailBytes: Int = 256) -> Data {
        let jsonData = Data(json.utf8)
        var out = Data(NeutrinoFV51Constants.magicBytes)
        var lenLE = UInt64(jsonData.count).littleEndian
        withUnsafeBytes(of: &lenLE) { out.append(contentsOf: $0) }
        out.append(jsonData)
        if tailBytes > 0 { out.append(Data(count: tailBytes)) }
        return out
    }

    @Test("Round-trips synthetic FV51MAC1 container across aligned sub-2-bit, rotation, EoRA, and mmap file reads")
    func syntheticContainerRoundTripAndMmap() throws {
        let lut = Self.makeSyntheticLUT()
        let spec = NeutrinoFV51LinearSpec(outFeatures: 4, inFeatures: 32, scheme: .trellis(stepBits: 6))
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: 32, stepBits: 6)
        let packed = try NeutrinoFV51Decoder.packTrellisBitstream(
            seeds: [0x1234, 0x5678, 0x9ABC, 0xDEF0],
            transitions: (0 ..< (4 * 7)).map { UInt8(($0 * 11 + 3) & 0x3F) },
            spec: spec
        )
        let metadata = NeutrinoFV51Metadata(
            alignment: 64,
            bitRate: NeutrinoFV51BitRateMetadata(
                averageBPW: 1.45, moeTierBPW: [1.25, 1.50], attnBits: [4, 4, 5, 5],
                codebook: NeutrinoFV51CodebookMetadata()
            ),
            side: NeutrinoFV51SideMetadata(
                sideTensorCount: 475,
                headMeta: NeutrinoFV51TierCounts(n0: 58, n4: 32_768, n3: 65_536, nt: 101_696),
                embedMeta: NeutrinoFV51TierCounts(n0: 58, n4: 16_384, n3: 32_768, nt: 150_848)
            )
        )
        let payloads: [NeutrinoFV51TensorPayload] = [
            NeutrinoFV51TensorPayload(name: "exp_lut_i8", dtype: .i8, shape: [1024, 4], payload: Data(lut.map { UInt8(bitPattern: $0) })),
            NeutrinoFV51TensorPayload(name: "L0.moe.gu_pay", dtype: .u8, shape: [4, bpr], payload: Data(packed)),
            NeutrinoFV51TensorPayload(name: "L0.moe.gu_al", dtype: .f16, shape: [4], payload: Self.encodeLittleEndian([Float16(0.25), 0.5, 0.75, 1.0].map(\.bitPattern))),
            NeutrinoFV51TensorPayload(name: "L0.sg.gu", dtype: .f32, shape: [32], payload: Self.encodeLittleEndian((0 ..< 32).map { Float($0 % 2 == 0 ? 1.0 : -1.0).bitPattern })),
            NeutrinoFV51TensorPayload(name: "L0.moe.meta", dtype: .u32, shape: [1, 4], payload: Self.encodeLittleEndian([UInt32(0), 64, 1, 6])),
        ]
        let binary = try NeutrinoFV51Container.encode(metadata: metadata, tensors: payloads)
        let parsed = try NeutrinoFV51Container.parse(data: binary)
        #expect(parsed.metadata == metadata)
        #expect(parsed.metadata.bitRate?.isSub2Bit == true)
        #expect(parsed.orderedTensors.count == payloads.count)
        for item in payloads {
            let entry = try parsed.tensorEntry(named: item.name)
            #expect(entry.offset.isMultiple(of: 64))
            #expect(entry.offset >= parsed.headerEndOffset)
            #expect(try parsed.tensorBytes(named: item.name, in: binary) == item.payload)
        }
        let dir = FileManager.default.temporaryDirectory.appending(component: "fv51-mmap-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let fileURL = dir.appending(component: "neutrino-2-mac.weights")
        try binary.write(to: fileURL)
        let mapped = try NeutrinoFV51Container.parse(fileURL: fileURL, under: dir)
        #expect(mapped.container == parsed)
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51Container.parse(fileURL: dir.appending(component: "../escape.weights"), under: dir)
        }
    }

    @Test("Rejects truncated prefixes, bad magic, empty/oversized/overflowing headers, and bad format or version")
    func rejectsMalformedPrefixesAndHeaders() {
        #expect(throws: NeutrinoFV51Error.truncated(expected: 16, actual: 8)) {
            _ = try NeutrinoFV51Container.parse(data: Data(repeating: 0, count: 8))
        }
        var badMagic = Data("GGUF0001".utf8)
        badMagic.append(Self.encodeLittleEndian([UInt64(16)]))
        badMagic.append(Data(repeating: 0x20, count: 16))
        #expect(throws: NeutrinoFV51Error.invalidMagic("GGUF0001")) {
            _ = try NeutrinoFV51Container.parse(data: badMagic)
        }
        var zeroHeader = Data(NeutrinoFV51Constants.magicBytes)
        zeroHeader.append(Self.encodeLittleEndian([UInt64(0)]))
        #expect(throws: NeutrinoFV51Error.self) { _ = try NeutrinoFV51Container.parse(data: zeroHeader) }
        var hugeHeader = Data(NeutrinoFV51Constants.magicBytes)
        hugeHeader.append(Self.encodeLittleEndian([NeutrinoFV51Constants.maxHeaderBytes + 1]))
        #expect(throws: NeutrinoFV51Error.headerTooLarge(length: NeutrinoFV51Constants.maxHeaderBytes + 1, limit: NeutrinoFV51Constants.maxHeaderBytes)) {
            _ = try NeutrinoFV51Container.parse(data: hugeHeader)
        }
        var overflowHeader = Data(NeutrinoFV51Constants.magicBytes)
        overflowHeader.append(Self.encodeLittleEndian([UInt64.max - 4]))
        #expect(throws: NeutrinoFV51Error.headerTooLarge(length: UInt64.max - 4, limit: NeutrinoFV51Constants.maxHeaderBytes)) {
            _ = try NeutrinoFV51Container.parse(data: overflowHeader)
        }
        var truncatedJSON = Data(NeutrinoFV51Constants.magicBytes)
        truncatedJSON.append(Self.encodeLittleEndian([UInt64(128)]))
        truncatedJSON.append(Data(#"{"format":"fermion_v51_mac_v1"}"#.utf8))
        #expect(throws: NeutrinoFV51Error.truncated(expected: 144, actual: UInt64(truncatedJSON.count))) {
            _ = try NeutrinoFV51Container.parse(data: truncatedJSON)
        }
        #expect(throws: NeutrinoFV51Error.unsupportedFormat("other_v1")) {
            _ = try NeutrinoFV51Container.parse(data: Self.makeRawContainer(json: #"{"format":"other_v1","tensors":{}}"#))
        }
        #expect(throws: NeutrinoFV51Error.unsupportedVersion(2)) {
            _ = try NeutrinoFV51Container.parse(data: Self.makeRawContainer(json: #"{"format":"fermion_v51_mac_v1","version":2,"tensors":{}}"#))
        }
        #expect(throws: NeutrinoFV51Error.invalidAlignment(48)) {
            _ = try NeutrinoFV51Container.parse(data: Self.makeRawContainer(json: #"{"format":"fermion_v51_mac_v1","alignment":48,"tensors":{}}"#))
        }
    }
}

extension NeutrinoFV51ContainerTests {
    @Test("Rejects misaligned, overlapping, overflowing, duplicate, out-of-bounds, and invalid-dimension tensors")
    func rejectsCorruptTensorDirectoryEntries() {
        let base = #"{"format":"fermion_v51_mac_v1","alignment":64,"tensors":"#
        let misaligned = Self.makeRawContainer(json: base + #"{"a":{"offset":193,"nbytes":16,"dtype":"u8","shape":[16]}}}"#, tailBytes: 512)
        #expect(throws: NeutrinoFV51Error.misalignedTensor(name: "a", offset: 193, alignment: 64)) {
            _ = try NeutrinoFV51Container.parse(data: misaligned)
        }
        let overflowJSON = base + #"{"a":{"offset":\#(UInt64.max - 63),"nbytes":128,"dtype":"u8","shape":[128]}}}"#
        #expect(throws: NeutrinoFV51Error.offsetOverflow(name: "a")) {
            _ = try NeutrinoFV51Container.parse(data: Self.makeRawContainer(json: overflowJSON, tailBytes: 512))
        }
        let overlapping = Self.makeRawContainer(
            json: base + #"{"a":{"offset":256,"nbytes":128,"dtype":"u8","shape":[128]},"b":{"offset":320,"nbytes":64,"dtype":"u8","shape":[64]}}}"#,
            tailBytes: 512
        )
        #expect(throws: NeutrinoFV51Error.overlappingTensors(first: "a", second: "b")) {
            _ = try NeutrinoFV51Container.parse(data: overlapping)
        }
        let duplicate = Self.makeRawContainer(
            json: base + #"[{"name":"dup","offset":256,"nbytes":16,"dtype":"u8","shape":[16]},{"name":"dup","offset":320,"nbytes":16,"dtype":"u8","shape":[16]}]}"#,
            tailBytes: 512
        )
        #expect(throws: NeutrinoFV51Error.duplicateTensor(name: "dup")) {
            _ = try NeutrinoFV51Container.parse(data: duplicate)
        }
        for bad in [
            Self.makeRawContainer(json: base + #"{"a":{"offset":256,"nbytes":1024,"dtype":"u8","shape":[1024]}}}"#, tailBytes: 128),
            Self.makeRawContainer(json: base + #"{"a":{"offset":64,"nbytes":16,"dtype":"u8","shape":[16]}}}"#, tailBytes: 512),
        ] {
            #expect(throws: NeutrinoFV51Error.self) { _ = try NeutrinoFV51Container.parse(data: bad) }
        }
        let badDims = Self.makeRawContainer(json: base + #"{"a":{"offset":256,"nbytes":16,"dtype":"u8","shape":[0,16]}}}"#, tailBytes: 512)
        #expect(throws: NeutrinoFV51Error.invalidDimensions(name: "a", shape: [0, 16])) {
            _ = try NeutrinoFV51Container.parse(data: badDims)
        }
        let badSize = Self.makeRawContainer(json: base + #"{"a":{"offset":256,"nbytes":32,"dtype":"f16","shape":[8]}}}"#, tailBytes: 512)
        #expect(throws: NeutrinoFV51Error.byteSizeMismatch(name: "a", expected: 16, actual: 32)) {
            _ = try NeutrinoFV51Container.parse(data: badSize)
        }
    }

    @Test("Rejects invalid sub-2-bit rate metadata, bad codebook metadata, and mismatched codebook tensor shape")
    func rejectsInvalidBitRateAndCodebookMetadata() {
        let invalidJSONs = [
            #"{"format":"fermion_v51_mac_v1","avg_bpw":12.5,"tensors":{}}"#,
            #"{"format":"fermion_v51_mac_v1","moe_tier_bpw":[1.45,2.5],"tensors":{}}"#,
            #"{"format":"fermion_v51_mac_v1","attn_bits":[4,9],"tensors":{}}"#,
            #"{"format":"fermion_v51_mac_v1","codebook":{"lut_entries":777,"vector_dim":4,"cb128k_entries":16384,"state_bits":16,"group_size":128},"tensors":{}}"#,
        ]
        for json in invalidJSONs {
            #expect(throws: NeutrinoFV51Error.self) { _ = try NeutrinoFV51Container.parse(data: Self.makeRawContainer(json: json)) }
        }
        let badLUTShape = Self.makeRawContainer(
            json: #"{"format":"fermion_v51_mac_v1","alignment":64,"codebook":{"lut_entries":1024,"vector_dim":4,"cb128k_entries":16384,"state_bits":16,"group_size":128},"tensors":{"exp_lut_i8":{"offset":512,"nbytes":2048,"dtype":"i8","shape":[512,4]}}}"#,
            tailBytes: 3000
        )
        #expect(throws: NeutrinoFV51Error.self) { _ = try NeutrinoFV51Container.parse(data: badLUTShape) }
    }
}

private struct TrellisParityCase {
    let rows: Int
    let cols: Int
    let stepBits: Int
    let blocks: Int
    let seedOffset: Int
}

@Suite("Neutrino-2 FV51MAC1 sub-2-bit MLX vs CPU reference #228 parity (#1783)", .serialized)
struct NeutrinoFV51DecoderParityTests {
    private static func makeSafeLUT(seed: Int) -> [Int8] {
        (0 ..< (NeutrinoFV51Constants.trellisLUTEntries * NeutrinoFV51Constants.trellisVectorDim)).map { idx in
            Int8(((idx * (31 + seed * 2) + 17 + seed) % 255) - 127)
        }
    }

    private static func makeOrthogonalBlockMatrix(blocks: Int) -> [Float] {
        var mat = [Float](repeating: 0, count: blocks * blocks)
        let (c, s) = (Foundation.cos(Float(0.43)), Foundation.sin(Float(0.43)))
        for i in 0 ..< blocks { mat[i * blocks + i] = 1.0 }
        var pair = 0
        while pair + 1 < blocks {
            mat[pair * blocks + pair] = c
            mat[pair * blocks + pair + 1] = -s
            mat[(pair + 1) * blocks + pair] = s
            mat[(pair + 1) * blocks + pair + 1] = c
            pair += 2
        }
        return mat
    }

    private static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        var best: Float = 0
        for (a, b) in zip(lhs, rhs) { best = Swift.max(best, Swift.abs(a - b)) }
        return best
    }

    @Test("Trellis 16-bit mixer is bijective over all 65,536 codes and LUT validation rejects -128 fail-closed")
    func trellisMixerBijectionAndMinus128Rejection() throws {
        var seen = [Bool](repeating: false, count: 65_536)
        for code in 0 ..< 65_536 {
            let mixed = Int(NeutrinoFV51Decoder.mixTrellisCode16(UInt16(code)))
            #expect(!seen[mixed])
            seen[mixed] = true
        }
        var badLUT = Self.makeSafeLUT(seed: 1)
        badLUT[513] = Int8.min
        let spec = NeutrinoFV51LinearSpec(outFeatures: 4, inFeatures: 16, scheme: .trellis(stepBits: 6))
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: 16, stepBits: 6)
        let packed = [UInt8](repeating: 0x5A, count: 4 * bpr)
        let scales = [Float](repeating: 0.1, count: 4)
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51Decoder.cpuDequantizeTrellis(packed: packed, scales: scales, lutI8: badLUT, spec: spec)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51Decoder.dequantizeTrellis(
                packed: MLXArray(packed, [4, bpr]), scales: MLXArray(scales, [4]), lutI8: MLXArray(badLUT, [1024, 4]), spec: spec
            )
        }
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try NeutrinoFV51Linear(
                packed: MLXArray(packed, [4, bpr]), scales: MLXArray(scales, [4]), codebook: MLXArray(badLUT, [1024, 4]), spec: spec
            )
        }
    }

    @Test("#228 parity: sub-2-bit Trellis dequantization and NeutrinoFV51Linear matmul match CPU across shapes and dtypes")
    func trellisDequantAndLinearMatmulParity() throws {
        let lut = Self.makeSafeLUT(seed: 3)
        let lutArray = MLXArray(lut, [1024, 4])
        let cases: [TrellisParityCase] = [
            TrellisParityCase(rows: 8, cols: 32, stepBits: 4, blocks: 4, seedOffset: 0),
            TrellisParityCase(rows: 12, cols: 48, stepBits: 5, blocks: 3, seedOffset: 97),
            TrellisParityCase(rows: 16, cols: 64, stepBits: 6, blocks: 4, seedOffset: 194),
        ]
        for testCase in cases {
            try verifyTrellisParityCase(testCase, lut: lut, lutArray: lutArray)
        }
    }
}

extension NeutrinoFV51DecoderParityTests {
    private func verifyTrellisParityCase(_ c: TrellisParityCase, lut: [Int8], lutArray: MLXArray) throws {
        let spec = NeutrinoFV51LinearSpec(outFeatures: c.rows, inFeatures: c.cols, scheme: .trellis(stepBits: c.stepBits))
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: c.cols, stepBits: c.stepBits)
        let seeds = (0 ..< c.rows).map { UInt16((($0 + 1) * 40503 + c.seedOffset) & 0xFFFF) }
        let mask = UInt8((1 << c.stepBits) - 1)
        let transitions = (0 ..< (c.rows * (c.cols / 4 - 1))).map { UInt8(($0 * 29 + c.seedOffset + 7) & Int(mask)) }
        let packed = try NeutrinoFV51Decoder.packTrellisBitstream(seeds: seeds, transitions: transitions, spec: spec)
        let scales = (0 ..< c.rows).map { Float(Float16(0.005 + Float($0 % 7) * 0.0015)) }
        let cpuWeight = try NeutrinoFV51Decoder.cpuDequantizeTrellis(packed: packed, scales: scales, lutI8: lut, spec: spec)
        let packedArr = MLXArray(packed, [c.rows, bpr])
        let scalesArr = MLXArray(scales.map(Float16.init), [c.rows])
        for dtype in [DType.float32, DType.bfloat16] {
            let mlxWeight = try NeutrinoFV51Decoder.dequantizeTrellis(
                packed: packedArr, scales: scalesArr, lutI8: lutArray, spec: spec, dtype: dtype
            )
            let expected = MLXArray(cpuWeight, [c.rows, c.cols]).asType(dtype)
            eval(mlxWeight, expected)
            #expect(MLX.max(MLX.abs(mlxWeight.asType(.float32) - expected.asType(.float32))).item(Float.self) < 1e-6)
        }
        try verifyLinearForward(
            packedArr: packedArr, scalesArr: scalesArr, lutArray: lutArray, cpuWeight: cpuWeight, spec: spec, blocks: c.blocks
        )
    }

    private func verifyLinearForward(
        packedArr: MLXArray, scalesArr: MLXArray, lutArray: MLXArray,
        cpuWeight: [Float], spec: NeutrinoFV51LinearSpec, blocks: Int
    ) throws {
        let sg = (0 ..< spec.inFeatures).map { ($0 % 3 == 0) ? Float(-1.0) : Float(1.0) }
        let qMat = Self.makeOrthogonalBlockMatrix(blocks: blocks)
        let rank = 4
        let eoraA = (0 ..< (spec.outFeatures * rank)).map { Float(($0 % 9) - 4) * 0.02 }
        let eoraB = (0 ..< (rank * spec.inFeatures)).map { Float(($0 % 7) - 3) * 0.02 }
        let bias = (0 ..< spec.outFeatures).map { Float($0 - spec.outFeatures / 2) * 0.01 }
        let extras = NeutrinoFV51LinearExtras(
            bias: MLXArray(bias, [spec.outFeatures]),
            basis: NeutrinoFV51BasisRotation(sg: MLXArray(sg, [spec.inFeatures]), qMatrix: MLXArray(qMat, [blocks, blocks])),
            eora: NeutrinoFV51EoRAAdapter(a: MLXArray(eoraA, [spec.outFeatures, rank]), b: MLXArray(eoraB, [rank, spec.inFeatures]))
        )
        let linear = try NeutrinoFV51Linear(packed: packedArr, scales: scalesArr, codebook: lutArray, spec: spec, extras: extras)
        #expect(linear.shape == (spec.outFeatures, spec.inFeatures))
        #expect(linear.groupSize == 4)
        for dtype in [DType.float32, DType.bfloat16] {
            let tokens = 3
            let rawX = (0 ..< (tokens * spec.inFeatures)).map { Float(($0 * 17 % 23) - 11) * 0.05 }
            let xArr = MLXArray(rawX, [1, tokens, spec.inFeatures]).asType(dtype)
            let xEffective = xArr.asType(.float32)
            eval(xEffective)
            let xHost = xEffective.asArray(Float.self)
            let xRotCPU = try NeutrinoFV51Decoder.cpuApplyBasisRotation(
                x: xHost, tokens: tokens, inFeatures: spec.inFeatures, sg: sg, qMatrix: qMat, blocks: blocks
            )
            var cpuY = try NeutrinoFV51Decoder.cpuReferenceMatmul(x: xRotCPU, weight: cpuWeight, tokens: tokens, spec: spec, bias: bias)
            let lowRank = try NeutrinoFV51Decoder.cpuReferenceMatmul(
                x: xHost, weight: eoraB, tokens: tokens, spec: NeutrinoFV51LinearSpec(outFeatures: rank, inFeatures: spec.inFeatures, scheme: spec.scheme)
            )
            let eoraDelta = try NeutrinoFV51Decoder.cpuReferenceMatmul(
                x: lowRank, weight: eoraA, tokens: tokens, spec: NeutrinoFV51LinearSpec(outFeatures: spec.outFeatures, inFeatures: rank, scheme: spec.scheme)
            )
            for i in cpuY.indices { cpuY[i] += eoraDelta[i] }
            let yMLX = linear(xArr)
            #expect(yMLX.dtype == dtype)
            #expect(yMLX.shape == [1, tokens, spec.outFeatures])
            let yF32 = yMLX.asType(.float32)
            eval(yF32)
            #expect(Self.maxAbsDiff(yF32.asArray(Float.self), cpuY) < (dtype == .float32 ? 1e-4 : 3e-2))
        }
    }

    @Test("#228 parity: NF3/NF4/NF5 dequantization, container load, and NeutrinoFV51Linear matmul match CPU")
    func normalFloatDequantContainerLoadAndMatmulParity() throws {
        for bits in 3 ... 5 {
            let (rows, cols, groupSize) = (8, 32, 16)
            let spec = NeutrinoFV51LinearSpec(outFeatures: rows, inFeatures: cols, scheme: .normalFloat(bits: bits, groupSize: groupSize))
            let bpr = try NeutrinoFV51Decoder.normalFloatBytesPerRow(inFeatures: cols, bits: bits, groupSize: groupSize)
            let centroids = try NeutrinoFV51Decoder.defaultNormalFloatCentroids(bits: bits)
            let modulus = 1 << bits
            let packed = try NeutrinoFV51Decoder.packNormalFloatBitstream(
                indices: (0 ..< (rows * cols)).map { UInt8(($0 * 13 + bits * 5) % modulus) }, spec: spec
            )
            let groups = cols / groupSize
            let scales = (0 ..< (rows * groups)).map { Float(Float16(0.125 + Float($0 % 5) * 0.0625)) }
            let cpuWeight = try NeutrinoFV51Decoder.cpuDequantizeNormalFloat(packed: packed, scales: scales, centroids: centroids, spec: spec)
            let binary = try NeutrinoFV51Container.encode(
                metadata: NeutrinoFV51Metadata(alignment: 64),
                tensors: [
                    NeutrinoFV51TensorPayload(name: "attn.pay", dtype: .u8, shape: [rows, bpr], payload: Data(packed)),
                    NeutrinoFV51TensorPayload(name: "attn.sc", dtype: .f16, shape: [rows, groups], payload: Self.encodeU16(scales.map { Float16($0).bitPattern })),
                    NeutrinoFV51TensorPayload(name: "attn.cb", dtype: .f32, shape: [modulus], payload: Self.encodeU32(centroids.map(\.bitPattern))),
                ]
            )
            let container = try NeutrinoFV51Container.parse(data: binary)
            let linear = try NeutrinoFV51Linear.load(
                from: container, data: binary, spec: spec,
                tensorNames: NeutrinoFV51LinearTensorNames(packed: "attn.pay", scales: "attn.sc", codebook: "attn.cb")
            )
            for dtype in [DType.float32, DType.bfloat16] {
                let wMLX = try linear.dequantizedWeight(dtype: dtype)
                let wExpected = MLXArray(cpuWeight, [rows, cols]).asType(dtype)
                eval(wMLX, wExpected)
                #expect(MLX.max(MLX.abs(wMLX.asType(.float32) - wExpected.asType(.float32))).item(Float.self) < 1e-6)
                let xMLX = MLXArray((0 ..< (2 * cols)).map { Float(($0 % 11) - 5) * 0.1 }, [2, cols]).asType(dtype)
                let xEff = xMLX.asType(.float32)
                eval(xEff)
                let yCPU = try NeutrinoFV51Decoder.cpuReferenceMatmul(x: xEff.asArray(Float.self), weight: cpuWeight, tokens: 2, spec: spec)
                let yMLX = linear(xMLX)
                #expect(yMLX.dtype == dtype)
                let yF32 = yMLX.asType(.float32)
                eval(yF32)
                #expect(Self.maxAbsDiff(yF32.asArray(Float.self), yCPU) < (dtype == .float32 ? 1e-5 : 3e-2))
            }
        }
    }

    private static func encodeU16(_ values: [UInt16]) -> Data {
        var d = Data(capacity: values.count * 2)
        for v in values { var le = v.littleEndian; withUnsafeBytes(of: &le) { d.append(contentsOf: $0) } }
        return d
    }

    private static func encodeU32(_ values: [UInt32]) -> Data {
        var d = Data(capacity: values.count * 4)
        for v in values { var le = v.littleEndian; withUnsafeBytes(of: &le) { d.append(contentsOf: $0) } }
        return d
    }
}
