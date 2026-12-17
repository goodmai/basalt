import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Strata-Metal Wave 6 Grouped Expdec, SmallM IL, Geo Prelude & Orca GGUF (F57-F60)", .serialized)
struct StrataWave6KernelsAndGGUFTests {
    @Test("F57: Grouped unique-expert Metal kernel matches stock gatherMM across reuse and out-of-range indices",
          arguments: [GGMLType.iq3S, .iq2XS, .q2_0, .iq4NL])
    func groupedExpdecKernelParity(type: GGMLType) throws {
        let (experts, outputs, inputs) = (6, 24, 256)
        let weights = GSQRCOExpertKernelTests.deterministicWeights(experts: experts, outputs: outputs, inputs: inputs)
        let (packed, spec) = try GSQRCOExpertEncoder.encodeExperts(weights, type: type)
        let dequant = try GSQRCOExpertEncoder.dequantizeExperts(packed, spec: spec, dtype: .float32)

        let indices = MLXArray([Int32(2), 4, 2, 2, 0, -1, 4, 2], [4, 2])
        let x = GSQRCOExpertKernelTests.deterministicInput(shape: [4, inputs]).asType(.float16)
        let grouped = GSQRCOExpertMetal.groupedGatherMatmul(x, packed: packed, indices: indices, spec: spec)
        let ref = GSQRCOExpertMetal.referenceGatherMatmul(x, packed: packed, indices: indices, spec: spec)
        let single = GSQRCOExpertMetal.gatherMatmul(x, packed: packed, indices: indices, spec: spec)
        eval(grouped, ref, single, dequant)
        #expect(grouped.shape == [4, 2, outputs] && grouped.dtype == .float16)
        let gapRef = GSQRCOExpertKernelTests.maxAbsError(grouped, ref)
        let gapSingle = GSQRCOExpertKernelTests.maxAbsError(grouped, single)
        #expect(gapRef < 0.05, "\(type.name) ref gap=\(gapRef)")
        #expect(gapSingle < 1e-3, "\(type.name) single gap=\(gapSingle)")
    }

    @Test("F58: Small-M interleaved matvec policy, autotuner 3% filter, and GPU parity across variants")
    func smallMInterleavedPolicyAndParity() throws {
        let policy = SmallMDispatchPolicy(chipClass: .mMax)
        let q4Choice = policy.choice(type: .q4K, m: 3, outputRows: 4096)
        #expect(q4Choice.rowsPerSimdgroup == 4 && q4Choice.hoistLoads)

        let parsed = SmallMDispatchPolicy.parseSpec("q4K:0:0,2,4,20,20")
        let custom = SmallMDispatchPolicy(chipClass: .mBase, overrides: parsed)
        #expect(custom.choice(type: .q4K, m: 2, outputRows: 8192) == SmallMDispatchChoice(rowsPerSimdgroup: 4, hoistLoads: true))

        let report = SmallMAutotuner.emitCalibratedTable(
            chipClass: .mPro,
            measurements: [
                SmallMMeasurement(
                    type: .q4K,
                    bucket: .m2to4,
                    rowClass: .r4k,
                    baselineNs: 100.0,
                    candidate: SmallMDispatchChoice(rowsPerSimdgroup: 2, hoistLoads: false),
                    candidateNs: 98.0
                ),
                SmallMMeasurement(
                    type: .q4K,
                    bucket: .m2to4,
                    rowClass: .r8k,
                    baselineNs: 100.0,
                    candidate: SmallMDispatchChoice(rowsPerSimdgroup: 4, hoistLoads: true),
                    candidateNs: 85.0
                ),
            ]
        )
        #expect(report.calibratedCells["q4K:0"]?[1] == .fallback)
        #expect(report.calibratedCells["q4K:0"]?[2] == SmallMDispatchChoice(rowsPerSimdgroup: 4, hoistLoads: true))
        #expect(SmallMAutotuner.verifyParityOnTinyShapes(types: [.q3K, .q4K, .iq4XS, .iq3S], mValues: [2, 4]))
    }

    @Test("F59: ModelGeometryMSLPrelude emits delta macros for Qwen4-35B-A3B vs Flash-Next defaults")
    func modelGeometryMSLPreludeMacros() {
        let flashMacros = ModelGeometryMSLPrelude.macros(for: .flashNext)
        #expect(flashMacros.isEmpty)

        let liteMacros = ModelGeometryMSLPrelude.macros(for: .qwen4Lite35B)
        #expect(liteMacros.contains("#define GEO_N 2048"))
        #expect(liteMacros.contains("#define GEO_NL 40"))
        #expect(liteMacros.contains("#define GEO_QH 16"))
        #expect(liteMacros.contains("#define GEO_NEXP 256"))
    }

    @Test("F60: Q5_0 PLE streaming, split shard discovery, compat-bf16 receipt, and MTP eh_proj split")
    func orcaQ5PLEAndCompatBF16AndMTPSidecar() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "orca-w6-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let s1 = dir.appending(component: "Orca-00001-of-00002.gguf")
        let s2 = dir.appending(component: "Orca-00002-of-00002.gguf")
        try Self.writeMinimalQ50PLEGGUF(to: s1, rows: 4, dim: 32)
        try Self.writeMinimalHCAndExpertGGUF(to: s2)
        let resolved = try GGUFShardResolver.resolveSplitShardsChecked(from: s1)
        #expect(resolved == [s1, s2])

        let store = try NGramRowStore(pleGGUF: s1)
        defer { store.close() }
        let pleRows = try store.lookup([0, 3])
        eval(pleRows)
        #expect(pleRows.shape == [2, 32] && pleRows.dtype == .bfloat16)

        let compatOut = dir.appending(component: "compat-pack")
        let receipt = try GGUFCompatBF16Exporter.export(
            from: s1,
            outputDirectory: compatOut,
            layout: GGUFQwen4ExpLayout(),
            trunkLayers: 40
        )
        #expect(receipt.convertedCount == 1)
        #expect(receipt.skippedInPlaceCount >= 2)
        #expect(FileManager.default.fileExists(atPath: compatOut.appending(component: GGUFCompatBF16Exporter.receiptFilename).path))

        let ehProj = MLXArray(Array(0 ..< 8).map(Float.init), [2, 4])
        let (fcEmb, fcHid) = try Qwen4MTPSidecarImporter.splitEHProj(ehProj)
        #expect(fcEmb.shape == [2, 2] && fcHid.shape == [2, 2])
        #expect(Qwen4MTPSidecarImporter.remapTensorName("nextn.hc_head_norm.weight") == "hyper_connection_mixer.hc_norm.weight")
        #expect(Qwen4MTPSidecarImporter.remapTensorName("blk.40.attn_norm.weight", trunkLayers: 40) == "mtp.layers.0.input_layernorm.weight")
        #expect(Qwen4MTPSidecarImporter.remapTensorName("blk.39.attn_norm.weight", trunkLayers: 40) == nil)
    }
}

private extension StrataWave6KernelsAndGGUFTests {
    static func writeMinimalQ50PLEGGUF(to url: URL, rows: Int, dim: Int) throws {
        let blockBytes = GGUFLegacyOrTernaryType.q5_0.block.bytes
        let payload = Data(repeating: 0x11, count: rows * (dim / 32) * blockBytes)
        let data = encodeGGUF(tensors: [
            (name: "per_layer_token_embd.weight", rawType: GGUFLegacyOrTernaryType.q5_0.rawValue, dims: [dim, rows], payload: payload),
        ])
        try data.write(to: url)
    }

    static func writeMinimalHCAndExpertGGUF(to url: URL) throws {
        let hcPayload = Data(repeating: 0x22, count: (64 / 32) * GGMLType.q8_0.block.bytes)
        let expPayload = Data(repeating: 0x33, count: (64 / 32) * GGMLType.q4_0.block.bytes)
        let data = encodeGGUF(tensors: [
            (name: "blk.0.hc_attn_down.weight", rawType: GGMLType.q8_0.rawValue, dims: [32, 2], payload: hcPayload),
            (name: "blk.0.ffn_gate_exps.weight", rawType: GGMLType.q4_0.rawValue, dims: [32, 1, 2], payload: expPayload),
            (name: "blk.40.hc_attn_down.weight", rawType: GGMLType.q8_0.rawValue, dims: [32, 2], payload: hcPayload),
        ])
        try data.write(to: url)
    }

    static func encodeGGUF(tensors: [(name: String, rawType: UInt32, dims: [Int], payload: Data)]) -> Data {
        var out = Data()
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { out.append(contentsOf: $0) }
        }
        func appendString(_ s: String) {
            let utf8 = Array(s.utf8)
            appendLE(UInt64(utf8.count))
            out.append(contentsOf: utf8)
        }
        appendLE(GGUFFile.magic)
        appendLE(UInt32(3))
        appendLE(UInt64(tensors.count))
        appendLE(UInt64(0))
        var offset = 0
        for t in tensors {
            appendString(t.name)
            appendLE(UInt32(t.dims.count))
            for d in t.dims { appendLE(UInt64(d)) }
            appendLE(t.rawType)
            appendLE(UInt64(offset))
            offset += ((t.payload.count + 31) / 32) * 32
        }
        let pad = (32 - (out.count % 32)) % 32
        if pad > 0 { out.append(Data(count: pad)) }
        for t in tensors {
            out.append(t.payload)
            let p = (32 - (t.payload.count % 32)) % 32
            if p > 0 { out.append(Data(count: p)) }
        }
        return out
    }
}
