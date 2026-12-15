import BasaltCore
@testable import BasaltInference
import CryptoKit
import Foundation
import MLX
import Testing

@Suite("LookAtMyQuant pack format detection, bit-stream/trellis codec, RHT, and flash-split store tests (#1388)", .serialized)
struct LAMQPackAndFlashSplitTests {
    private func makeTempDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "lamq-p7-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func appendLittleEndian<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    @Test("Detects and parses lamq.json, inkling2-packed, turbo4-packed-1, and empty directories")
    func detectsLAMQInklingAndTurbo4Formats() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        #expect(try LAMQFormatDetector.detectFormat(in: emptyDir) == .none)

        let lamqDir = root.appending(component: "lamq")
        try FileManager.default.createDirectory(at: lamqDir, withIntermediateDirectories: true)
        let lamqJSON = """
            {"format":"lamq-1","matrices":{"w.weight":{"bits":3,"shape":[32,64],"out_rot":true,"in_seed":17,"family":"tr"}},"tables":{"embed":{"shape":[16,32],"block":32,"buckets":[{"program":"lm4","kind":"lm","rows":16,"bits":4,"slices":1}]}},"dense weights":1024}
            """
        try Data(lamqJSON.utf8).write(to: lamqDir.appending(component: "lamq.json"))
        guard case .lamq1(let lamqManifest) = try LAMQFormatDetector.detectFormat(in: lamqDir) else {
            Issue.record("expected lamq1")
            return
        }
        #expect(lamqManifest.denseWeights == 1024)
        #expect(lamqManifest.matrices["w.weight"]?.isTrellis == true)
        #expect(lamqManifest.matrices["w.weight"]?.wordsPerRow == 6)

        let inklingDir = root.appending(component: "inkling")
        try FileManager.default.createDirectory(at: inklingDir, withIntermediateDirectories: true)
        try Data(#"{"format":"inkling2-packed-v1-fast","packed_text_gb":4.1}"#.utf8)
            .write(to: inklingDir.appending(component: "manifest.json"))
        guard case .inkling2Packed(let inkManifest) = try LAMQFormatDetector.detectFormat(in: inklingDir) else {
            Issue.record("expected inkling2Packed")
            return
        }
        #expect(inkManifest.packedTextGB == 4.1)

        let turboDir = root.appending(component: "turbo4")
        try FileManager.default.createDirectory(at: turboDir, withIntermediateDirectories: true)
        let turboJSON = """
            {"format":"turbo4-packed-1","base_model":"Qwen/Qwen3.5-4B","bits_per_weight":4.125,"vocab_size":248320,"default_mtp_mlx":"eagle3_v4","mtp_drafters":{"eagle3_v4":{"file":"mtp_eagle3_v4.safetensors","prefix":"mtp_eagle3_v4"}},"layers":[{"idx":0,"is_fa":false},{"idx":3,"is_fa":true}]}
            """
        try Data(turboJSON.utf8).write(to: turboDir.appending(component: "meta.json"))
        guard case .turbo4Packed1(let turboManifest) = try LAMQFormatDetector.detectFormat(in: turboDir) else {
            Issue.record("expected turbo4Packed1")
            return
        }
        #expect(turboManifest.baseModel == "Qwen/Qwen3.5-4B")
        #expect(turboManifest.layers?.count == 2)
    }

    @Test("Parses inkling2-split-v2 split.json, validates dual-router spoofing guard, and rejects unaligned cold records")
    func parsesSplitV2AndRejectsMalformedManifests() throws {
        let dir = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"format":"inkling2-packed-v1"}"#.utf8).write(to: dir.appending(component: "manifest.json"))
        let splitJSON = """
            {"format":"inkling2-split-v2","cache_bytes":256000000,"kept_experts":1059,"kept_bytes":2599000000,"cold_experts":2013,"cold_bytes":5353000000,"page":16384,"embed":{"file":"embed_int8.bin","rows":16,"dim":32,"scales_offset":512},"l18":{"layer_idx":18,"flash_file":"l18_memory_flash.bin","ram_file":"l18_memory_ram.safetensors","special_ids":[199998,200000],"pkm":{"sub_k":1024,"n_heads":4,"key_dim":64,"top_k":16,"emb_dim":256,"silence_margin":0.15,"offset":0,"packed_bytes":1024,"scale_bytes":64,"num_rows":16},"tree":{"rank":16,"route_dim":64,"silence_margin":0.12,"trees":[{"num_nodes":31,"num_leaves":16,"max_depth":4,"offset":0,"packed_bytes":512,"scale_bytes":64}]}},"dual_routers":{"effort0_file":"routers_effort0.safetensors","he_file":"steering.safetensors","effort0_marker_ids":[200002,200004,34182,279,154554,150628,25,220,15,200010],"bypass_l18_on_effort0":true},"layers":[{"cold_file":"layer_00_cold.bin","experts":[{"kept":true,"gu":{"fid":1,"loc":0},"dn":{"fid":2,"loc":0}},{"kept":false,"gu":{"fid":1,"codes":128,"scales":16},"dn":{"fid":7,"codes":128,"scales":16,"outer":0.5},"off":0,"len":16384}]}]}
            """
        try Data(splitJSON.utf8).write(to: dir.appending(component: "split.json"))
        guard case .inkling2SplitV2(let packed, let split) = try LAMQFormatDetector.detectFormat(in: dir) else {
            Issue.record("expected inkling2SplitV2")
            return
        }
        #expect(packed?.format == "inkling2-packed-v1")
        #expect(split.page == 16384)
        #expect(split.l18?.layerIdx == 18)
        let marker = LAMQFlashSplitManifest.defaultEffort0MarkerIds
        let dr = try #require(split.dualRouters)
        #expect(LAMQFlashSplitManifest.detectRouterMode(promptIds: marker + [200000, 42], dualRouters: dr) == .effort0)
        #expect(LAMQFlashSplitManifest.detectRouterMode(promptIds: [200000, 200004] + marker, dualRouters: dr) == .highEffort)
        #expect(LAMQFlashSplitManifest.bypassL18(for: .effort0, dualRouters: dr))
        #expect(!LAMQFlashSplitManifest.bypassL18(for: .highEffort, dualRouters: dr))
        let delta = LAMQFlashSplitStats(calls: 10, kept: 7, cached: 2, reads: 1, bytesRead: 4096, readSeconds: 0.2)
            - LAMQFlashSplitStats(calls: 4, kept: 3, cached: 1, reads: 0, bytesRead: 0, readSeconds: 0.05)
        #expect(delta.calls == 6 && delta.kept == 4 && delta.cached == 1 && delta.reads == 1)
        #expect(throws: BasaltError.self) {
            _ = try LAMQFlashSplitManifest.parse(data: Data(splitJSON.replacingOccurrences(of: #""off":0"#, with: #""off":128"#).utf8))
        }
    }
}

extension LAMQPackAndFlashSplitTests {
    @Test("Bit-stream pack/unpack roundtrips across 1...8 bits for aligned and unaligned column widths")
    func bitStreamRoundtripsAcrossAllWidths() throws {
        for bits in 1 ... 8 {
            let modulus = UInt32(1 << bits)
            for columns in [32, 37, 64, 96] {
                let rows = 5
                let codes = (0 ..< (rows * columns)).map { UInt32(($0 * 131 + bits * 7) % Int(modulus)) }
                let packed = try LAMQBitStreamCodec.pack(codes, rows: rows, columns: columns, bits: bits)
                #expect(packed.wordsPerRow == ((columns + 31) / 32) * bits)
                #expect(try LAMQBitStreamCodec.unpack(packed.words, rows: rows, columns: columns, bits: bits) == codes)
                let asI32 = packed.words.map { Int32(bitPattern: $0) }
                #expect(try LAMQBitStreamCodec.unpackInt32(asI32, rows: rows, columns: columns, bits: bits) == codes)
            }
        }
    }

    @Test("Trellis 2^12 state stream pack/unpack matches random-access 12-bit window decoder")
    func trellisStreamRoundtripsAndMatchesRandomAccessWindow() throws {
        for bits in 1 ... 4 {
            let (rows, columns) = (4, 64)
            let symMask = UInt32((1 << bits) - 1)
            var states = [UInt32](repeating: 0, count: rows * columns)
            for r in 0 ..< rows {
                var state: UInt32 = 0
                for c in 0 ..< columns {
                    state = ((state << UInt32(bits)) | UInt32((r * 29 + c * 11 + bits) & Int(symMask))) & 4095
                    states[r * columns + c] = state
                }
            }
            let packed = try LAMQBitStreamCodec.packTrellisStates(states, rows: rows, columns: columns, bits: bits)
            #expect(try LAMQBitStreamCodec.unpackTrellisStates(packed.words, rows: rows, columns: columns, bits: bits) == states)
            verifyRandomAccessWindow(packed: packed, states: states, rows: rows, columns: columns, bits: bits)
        }
        #expect(throws: BasaltError.self) {
            _ = try LAMQBitStreamCodec.packTrellisStates([5, 10], rows: 1, columns: 2, bits: 2)
        }
    }

    private func verifyRandomAccessWindow(packed: LAMQPackedCodes, states: [UInt32], rows: Int, columns: Int, bits: Int) {
        let groups = columns / 32
        for r in 0 ..< rows {
            for g in 0 ..< groups {
                let gwBase = r * packed.wordsPerRow + (groups - 1 - g) * bits
                for k in 0 ..< 32 {
                    let bit = (31 - k) * bits
                    let (wi, off) = (bit >> 5, bit & 31)
                    var window = packed.words[gwBase + wi] >> UInt32(off)
                    if off + 12 > 32 && (wi + 1 < bits || g > 0) {
                        window |= packed.words[gwBase + wi + 1] << UInt32(32 - off)
                    }
                    #expect((window & 4095) == states[r * columns + g * 32 + k])
                }
            }
        }
    }

    @Test("Gaussian Lloyd-Max levels and Sylvester x Paley RHT forward/backward satisfy orthogonality")
    func lloydMaxAndRHTMath() throws {
        try Device.withDefaultDevice(.cpu) {
            let lm2 = try LAMQBitStreamCodec.gaussianLloydMaxLevels(bits: 2)
            for (a, b) in zip(lm2, [-1.5104, -0.4528, 0.4528, 1.5104] as [Float]) {
                #expect(abs(a - b) < 2e-4)
            }
            let lm4 = try LAMQBitStreamCodec.gaussianLloydMaxLevels(bits: 4)
            #expect(lm4.count == 16)
            for i in 1 ..< lm4.count {
                #expect(lm4[i] > lm4[i - 1])
            }
            for width in [32, 48, 96] {
                let (sylvester, paley) = try LAMQRHT.factor(width)
                #expect(sylvester * paley == width)
                var signList = [Float](repeating: 1, count: width)
                for idx in stride(from: 0, to: width, by: 3) { signList[idx] = -1 }
                let signs = MLXArray(signList, [width])
                var rawX = [Float](repeating: 0, count: 3 * width)
                for idx in rawX.indices { rawX[idx] = Float(idx % 19) * 0.125 - 1.0 }
                let x = MLXArray(rawX, [3, width])
                let roundtrip = try LAMQRHT.applyBackward(try LAMQRHT.applyForward(x, signs: signs), signs: signs)
                eval(roundtrip)
                #expect(MLX.max(MLX.abs(roundtrip - x)).item(Float.self) < 1e-4)
            }
        }
    }
}

extension LAMQPackAndFlashSplitTests {
    @Test("Reconstructs lamq.json + model.safetensors dense weights for Lloyd-Max and Trellis matrices")
    func lamqSafetensorsRoundtrip() throws {
        try Device.withDefaultDevice(.cpu) {
            let dir = try makeTempDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let (rows, cols) = (32, 64)
            let lmLevels = try LAMQBitStreamCodec.gaussianLloydMaxLevels(bits: 3)
            let lmCodes = (0 ..< (rows * cols)).map { UInt32(($0 * 5 + 1) % 8) }
            let lmPacked = try LAMQBitStreamCodec.pack(lmCodes, rows: rows, columns: cols, bits: 3)
            let lmScales = (0 ..< rows).map { Float16(0.5 + Float($0) * 0.02) }
            let sInLM = (0 ..< cols).map { ($0 % 2 == 0) ? Int8(1) : Int8(-1) }
            let sOutLM = (0 ..< rows).map { ($0 % 3 == 0) ? Int8(-1) : Int8(1) }

            var trStates = [UInt32](repeating: 0, count: rows * cols)
            for r in 0 ..< rows {
                var st: UInt32 = 0
                for c in 0 ..< cols {
                    st = ((st << 2) | UInt32((r + c) & 3)) & 4095
                    trStates[r * cols + c] = st
                }
            }
            let trPacked = try LAMQBitStreamCodec.packTrellisStates(trStates, rows: rows, columns: cols, bits: 2)
            let trTable = (0 ..< 4096).map { Float($0 - 2048) * 0.001 }
            let trScales = (0 ..< rows).map { Float16(1.25 - Float($0) * 0.01) }
            let sInTR = (0 ..< cols).map { ($0 % 5 == 0) ? Int8(-1) : Int8(1) }

            let manifest = LAMQManifest(matrices: [
                "w_lm": LAMQMatrixDescriptor(bits: 3, shape: [rows, cols], outRot: true, inSeed: 1),
                "w_tr": LAMQMatrixDescriptor(bits: 2, shape: [rows, cols], outRot: false, inSeed: 2, family: "tr"),
            ], denseWeights: 8)
            try JSONEncoder().encode(manifest).write(to: dir.appending(component: "lamq.json"))
            try MLX.save(arrays: [
                "w_lm.codes": MLXArray(lmPacked.words.map { Int32(bitPattern: $0) }, [rows, lmPacked.wordsPerRow]),
                "w_lm.scales": MLXArray(lmScales, [rows]), "w_lm.s_in": MLXArray(sInLM, [cols]), "w_lm.s_out": MLXArray(sOutLM, [rows]),
                "w_tr.codes": MLXArray(trPacked.words.map { Int32(bitPattern: $0) }, [rows, trPacked.wordsPerRow]),
                "w_tr.scales": MLXArray(trScales, [rows]), "w_tr.s_in": MLXArray(sInTR, [cols]),
                "trellis.k2": MLXArray(trTable, [4096]), "model.norm.weight": MLXArray([Float](repeating: 0.25, count: 8), [8]).asType(.bfloat16),
            ], url: dir.appending(component: "model.safetensors"))

            let loaded = try LAMQPackReader.loadLAMQModelWeights(directory: dir, dtype: .float32)
            let wLM = try #require(loaded.weights["w_lm"])
            let wTR = try #require(loaded.weights["w_tr"])
            let expLMPre = MLXArray(lmCodes.map { lmLevels[Int($0)] }, [rows, cols]) * MLXArray(lmScales.map { Float($0) }, [rows, 1])
            let expLM = try LAMQRHT.applyBackward(try LAMQRHT.applyBackward(expLMPre, signs: MLXArray(sInLM, [cols])).transposed(1, 0), signs: MLXArray(sOutLM, [rows])).transposed(1, 0)
            let expTR = try LAMQRHT.applyBackward(MLXArray(trStates.map { trTable[Int($0)] }, [rows, cols]) * MLXArray(trScales.map { Float($0) }, [rows, 1]), signs: MLXArray(sInTR, [cols]))
            eval(wLM, expLM, wTR, expTR)
            #expect(MLX.max(MLX.abs(wLM - expLM)).item(Float.self) < 1e-5)
            #expect(MLX.max(MLX.abs(wTR - expTR)).item(Float.self) < 1e-5)
        }
    }

    @Test("Loads opgraph-packed-1 artifact.json + weights.bin with SHA-256 verification and table alias sharing")
    func opgraphArtifactRoundtrip() throws {
        try Device.withDefaultDevice(.cpu) {
            let dir = try makeTempDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let (rows, cols) = (4, 32)
            var states = [UInt32](repeating: 0, count: rows * cols)
            for r in 0 ..< rows {
                var st: UInt32 = 0
                for c in 0 ..< cols {
                    st = ((st << 2) | UInt32((r + c * 3) & 3)) & 4095
                    states[r * cols + c] = st
                }
            }
            let packed = try LAMQBitStreamCodec.packTrellisStates(states, rows: rows, columns: cols, bits: 2)
            let scales: [Float] = [1.0, 1.5, 2.0, 2.5]
            let table = (0 ..< 4096).map { Float($0 % 17) * 0.25 - 2.0 }
            let signs = [Int8](repeating: 1, count: cols)
            let rawEntries: [(String, OpGraphTensorDType, [Int], Data)] = [
                ("w.g0.codes", .u32, [rows, packed.wordsPerRow], encodeU32Data(packed.words)),
                ("w.g0.rows", .u32, [rows], encodeU32Data([0, 1, 2, 3])),
                ("w.g0.scales", .f32, [rows], encodeF32Data(scales)),
                ("w.g0.table", .f32, [4096], encodeF32Data(table)),
                ("w.signs", .i8, [cols], Data(signs.map { UInt8(bitPattern: $0) })),
            ]
            var blob = Data()
            var specs: [String: OpGraphTensorSpec] = [:]
            for (name, dtype, shape, data) in rawEntries.sorted(by: { $0.0 < $1.0 }) {
                specs[name] = OpGraphTensorSpec(dtype: dtype, shape: shape, nbytes: data.count, offset: blob.count, sha256: sha256Hex(data))
                blob.append(data)
            }
            let anchor = specs["w.g0.table"]!
            specs["w2.g0.table"] = OpGraphTensorSpec(dtype: .f32, shape: [4096], nbytes: anchor.nbytes, offset: anchor.offset, sha256: anchor.sha256, aliasOf: "w.g0.table")
            let manifest = OpGraphPackedManifest(blobBytes: blob.count, tensors: specs, matrices: [
                "w": OpGraphMatrixSpec(kind: "grouped", shape: [rows, cols], signs: "w.signs", groups: [OpGraphGroupSpec(key: "w.g0", kind: "trellis", bits: 2, rows: rows, columns: cols)]),
                "w2": OpGraphMatrixSpec(kind: "table", shape: [rows, cols], buckets: [OpGraphMatrixBucket(rows: "w.g0.rows", matrix: OpGraphGroupedMatrixSpec(shape: [rows, cols], signs: "w.signs", groups: [OpGraphGroupSpec(key: "w2.g0", kind: "trellis", bits: 2, rows: rows, columns: cols)]))]),
            ])
            try blob.write(to: dir.appending(component: "weights.bin"))
            try JSONEncoder().encode(manifest).write(to: dir.appending(component: "artifact.json"))
            let loaded = try LAMQPackReader.loadOpGraphArtifact(directory: dir, verifyChecksums: true)
            #expect(loaded.tensors["w2.g0.table"]?.shape == [4096])
            let w = try #require(loaded.reconstructedMatrices["w"])
            let expected = try LAMQRHT.applyBackward(MLXArray((0 ..< rows).flatMap { r in (0 ..< cols).map { c in table[Int(states[r * cols + c])] * scales[r] } }, [rows, cols]), signs: MLXArray(signs, [cols]))
            eval(w, expected)
            #expect(MLX.max(MLX.abs(w - expected)).item(Float.self) < 1e-5)
            blob[0] ^= 0xFF
            try blob.write(to: dir.appending(component: "weights.bin"))
            #expect(throws: BasaltError.self) { _ = try LAMQPackReader.loadOpGraphArtifact(directory: dir, verifyChecksums: true) }
        }
    }
}

extension LAMQPackAndFlashSplitTests {
    private func encodeU32Data(_ arr: [UInt32]) -> Data {
        var d = Data(capacity: arr.count * 4)
        for v in arr { appendLittleEndian(v, to: &d) }
        return d
    }

    private func encodeF32Data(_ arr: [Float]) -> Data {
        var d = Data(capacity: arr.count * 4)
        for v in arr { appendLittleEndian(v.bitPattern, to: &d) }
        return d
    }

    private func buildSyntheticSplitFixture(in dir: URL, page: Int) throws -> (manifest: LAMQFlashSplitManifest, gu1: [UInt32], dn1: [UInt32], dn1Scales: [UInt8], gu2: [UInt32], embedInt8: [Int8], embedScales: [Float16]) {
        let gu1: [UInt32] = [0x1122_3344, 0x5566_7788]
        let dn1: [UInt32] = [0xAABB_CCDD, 0xEEFF_0011]
        let dn1Scales: [UInt8] = [0x12, 0x34, 0x56, 0x78]
        let gu2: [UInt32] = [0x0102_0304, 0x0506_0708]
        var rec1 = encodeU32Data(gu1)
        for s in [Float16(1.5), Float16(-0.5)] { appendLittleEndian(s.bitPattern, to: &rec1) }
        rec1.append(encodeU32Data(dn1))
        rec1.append(contentsOf: dn1Scales)
        var rec2 = encodeU32Data(gu2)
        for s in [Float16(2.0), Float16(3.0)] { appendLittleEndian(s.bitPattern, to: &rec2) }
        rec2.append(encodeU32Data([0x090A_0B0C, 0x0D0E_0F10]))
        for s in [Float16(-1.0), Float16(4.0)] { appendLittleEndian(s.bitPattern, to: &rec2) }
        var cold0 = Data(count: page * 2)
        cold0.replaceSubrange(0 ..< rec1.count, with: rec1)
        cold0.replaceSubrange(page ..< (page + rec2.count), with: rec2)
        try cold0.write(to: dir.appending(component: "layer_00_cold.bin"))
        let embedInt8: [Int8] = (0 ..< 32).map { Int8(($0 % 15) - 7) }
        let embedScales: [Float16] = [0.25, 0.5, 1.0, 2.0]
        var embedData = Data(embedInt8.map { UInt8(bitPattern: $0) })
        for s in embedScales { appendLittleEndian(s.bitPattern, to: &embedData) }
        try embedData.write(to: dir.appending(component: "embed_int8.bin"))
        let manifest = LAMQFlashSplitManifest(
            cacheBytes: rec1.count + rec2.count, page: page,
            embed: LAMQFlashSplitEmbed(file: "embed_int8.bin", rows: 4, dim: 8, scalesOffset: 32),
            layers: [LAMQFlashSplitLayer(coldFile: "layer_00_cold.bin", experts: [
                LAMQFlashSplitExpert(kept: true, gu: LAMQFlashSplitSide(fid: 4, loc: 0), dn: LAMQFlashSplitSide(fid: 5, loc: 0)),
                LAMQFlashSplitExpert(kept: false, gu: LAMQFlashSplitSide(fid: 4, codes: 8, scales: 4), dn: LAMQFlashSplitSide(fid: 7, codes: 8, scales: 4, outer: 0.75), off: 0, len: rec1.count),
                LAMQFlashSplitExpert(kept: false, gu: LAMQFlashSplitSide(fid: 4, codes: 8, scales: 4), dn: LAMQFlashSplitSide(fid: 5, codes: 8, scales: 4), off: page, len: rec2.count),
            ])]
        )
        try JSONEncoder().encode(manifest).write(to: dir.appending(component: "split.json"))
        return (manifest, gu1, dn1, dn1Scales, gu2, embedInt8, embedScales)
    }

    @Test("Flash-split actor routes kept/cold experts, performs page-aligned pread, and enforces pinned LRU eviction")
    func flashSplitStoreRoutesAndEvicts() async throws {
        let dir = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try buildSyntheticSplitFixture(in: dir, page: 4096)
        let recLen = fixture.manifest.layers[0].experts[1].len!
        let store = try LAMQFlashSplitStore(directory: dir, cacheBytesOverride: recLen)
        #expect(try await store.fetchExpert(layer: 0, expertID: 0) == .resident(guLoc: 0, dnLoc: 0, guFid: 4, dnFid: 5))
        guard case .cold(let p1, false) = try await store.fetchExpert(layer: 0, expertID: 1, pinnedInLayer: [1]) else {
            Issue.record("expected cold miss")
            return
        }
        #expect(p1.gu.codes == fixture.gu1 && p1.dn.codes == fixture.dn1 && p1.dn.outer == 0.75)
        let mlxDN = Device.withDefaultDevice(.cpu) {
            let arrays = p1.dn.toMLXArrays()
            eval(arrays.codes, arrays.scales, arrays.outer!)
            return arrays
        }
        #expect(mlxDN.scales.asArray(UInt8.self) == fixture.dn1Scales && mlxDN.outer?.item(Float.self) == 0.75)
        guard case .cold(_, true) = try await store.fetchExpert(layer: 0, expertID: 1, pinnedInLayer: [1]) else {
            Issue.record("expected cold hit")
            return
        }
        guard case .cold(let p2, false) = try await store.fetchExpert(layer: 0, expertID: 2, pinnedInLayer: [1]) else {
            Issue.record("expected cold miss for expert 2")
            return
        }
        #expect(p2.gu.codes == fixture.gu2)
        guard case .cold(_, true) = try await store.fetchExpert(layer: 0, expertID: 1, pinnedInLayer: [1]) else {
            Issue.record("expected pinned expert 1 to remain cached")
            return
        }
        let stats = await store.statsSnapshot()
        #expect(stats.kept == 1 && stats.cached == 2 && stats.reads == 2)
        await store.clearCache()
        await store.resetStats()
        #expect((await store.cacheUsageSnapshot()).entryCount == 0)
        await store.close()
        await #expect(throws: BasaltError.self) { _ = try await store.fetchExpert(layer: 0, expertID: 0) }
    }

    @Test("Flash-split actor handles concurrent fetches under TSan and decodes mmap int8 embeddings")
    func flashSplitConcurrentFetchesAndInt8Embed() async throws {
        let dir = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try buildSyntheticSplitFixture(in: dir, page: 4096)
        let store = try LAMQFlashSplitStore(directory: dir)
        try await withThrowingTaskGroup(of: Void.self) { group in
            for idx in 0 ..< 12 {
                let eid = idx % 3
                group.addTask { _ = try await store.fetchExpert(layer: 0, expertID: eid) }
            }
            try await group.waitForAll()
        }
        let batch = try await store.fetchExperts(layer: 0, expertIDs: [0, 1, 2])
        #expect(batch.count == 3)
        await store.close()

        let embed = try LAMQSplitInt8EmbedTable(directory: dir, embed: fixture.manifest.embed)
        let decoded = try embed.decodeRows([3, 1])
        for j in 0 ..< 8 {
            #expect(decoded[j] == Float(fixture.embedInt8[24 + j]) * Float(fixture.embedScales[3]))
            #expect(decoded[8 + j] == Float(fixture.embedInt8[8 + j]) * Float(fixture.embedScales[1]))
        }
        let tensor = try Device.withDefaultDevice(.cpu) {
            let t = try embed.lookup([2])
            eval(t)
            return t
        }
        #expect(tensor.shape == [1, 8])
    }
}
