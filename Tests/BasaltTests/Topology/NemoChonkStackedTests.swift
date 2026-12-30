import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Stacked Nano MXFP4 slices", TrainingScratch())
struct NemoChonkStackedTests {
    private let blocks = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]
    private static var sparseFiles: Bool {
        let dir = FileManager.default.temporaryDirectory
        return (try? dir.resourceValues(forKeys: [.volumeSupportsSparseFilesKey]).volumeSupportsSparseFiles) == true
    }

    private func marker(_ block: String, _ op: String, scale: Bool) -> UInt8? {
        guard block == "model.layers.7" || block == "mtp.layers.0" else { return nil }
        var tag: UInt8 = block == "model.layers.7" ? 10 : 50
        if op == "w2" { tag += 20 }
        if scale { tag += 10 }
        return tag
    }

    private func fixture(_ fault: String = "") throws -> URL {
        let dir = try TrainingScratch.make()
        var quant: [String: Any] = [:]
        var header: [String: Any] = [:]
        var cursor = 0
        var markers: [Int: UInt8] = [:]
        for block in blocks.map({ "model.layers.\($0)" }) + ["mtp.layers.0"] {
            for (op, rows, cols) in [("w1", 4096, 768), ("w2", 768, 4096)] {
                let key = "language_model.\(block).mlp.switch_mlp.\(op)"
                quant[key] = ["bits": 4, "group_size": fault == "quant" ? 64 : 32, "mode": "mxfp4"] as [String: Any]
                for scale in [false, true] {
                    let stride = scale ? 98_304 : 1_572_864
                    let name = key + (scale ? ".scales" : ".weight")
                    let end = cursor + 512 * stride
                    let shape = [512, rows, cols / (scale ? 32 : 8)]
                    header[name] = ["shape": fault == "axis" ? [rows, 512, shape[2]] : shape,
                                    "dtype": scale ? "U8" : "U32", "data_offsets": [cursor, end]] as [String: Any]
                    if let tag = marker(block, op, scale: scale) {
                        markers[cursor] = tag
                        markers[cursor + 511 * stride] = tag + 1
                        markers[end - 1] = tag + 2
                    }
                    cursor = end
                }
            }
        }
        if fault == "missing" { header.removeValue(forKey: "language_model.mtp.layers.0.mlp.switch_mlp.w2.scales") }
        let bytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        let file = dir.appending(component: "model.safetensors")
        try TopologyTestFixtures.writeRawSafetensors(
            to: file, headerData: bytes, payloadBytes: cursor, sparseTotalBytes: Int64(8 + bytes.count + cursor)
        )
        let handle = try FileHandle(forWritingTo: file)
        defer { try? handle.close() }
        for (offset, byte) in markers {
            try handle.seek(toOffset: UInt64(8 + bytes.count + offset))
            try handle.write(contentsOf: Data([byte]))
        }
        try writeConfig(dir, quant, fault)
        return dir
    }

    private func writeConfig(_ dir: URL, _ quant: [String: Any], _ fault: String) throws {
        var ffn = (0..<40).map { blocks.contains($0) ? "moe" : "none" }
        for index in [0, 1, 38, 39] { ffn[index] = "dense" }
        if fault == "mapping" { ffn.swapAt(6, 7) }
        if fault == "nonRouted" { ffn[2] = "unknown" }
        let text: [String: Any] = [
            "model_type": "mistral_large5", "hidden_size": 3072, "num_hidden_layers": 40,
            "moe_latent_size": 768, "moe_intermediate_size": 4096, "n_routed_experts": 512, "num_experts_per_tok": 10,
            "hybrid_layer_pattern": NemoChonkExpertLayout.pattern, "ffn_layer_types": ffn,
            "mtp_config": ["n_layers": 1, "is_moe": true] as [String: Any],
        ]
        try TopologyTestFixtures.writeJSON(
            ["model_type": "mistral_large5", "text_config": text, "quantization": quant, "quantization_config": quant] as [String: Any],
            to: dir.appending(component: "config.json")
        )
    }

    private func writeConflictingMTPQuantConfig(in dir: URL) throws {
        let url = dir.appending(component: "config.json")
        let data = try Data(contentsOf: url)
        var root = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var quantConfig = try #require(root["quantization_config"] as? [String: Any])
        quantConfig["language_model.mtp.layers.0.mlp.switch_mlp.w2"] = [
            "bits": 4, "group_size": 64, "mode": "mxfp4"
        ] as [String: Any]
        root["quantization_config"] = quantConfig
        try TopologyTestFixtures.writeJSON(root, to: url)
    }

    @Test(.enabled(if: sparseFiles, "Requires sparse files"))
    func boundedSlices() async throws {
        let dir = try fixture()
        var stream = try NemoChonkExpertStream(directory: dir, cacheBytes: 2 * 3_342_336)
        defer { stream.close() }
        let result = try await stream.select(.decoder(12), ids: [511, 0, 511])
        try #require(result.map(\.id) == [511, 0, 511])
        #expect(result[0] == result[2])
        #expect(result[0].tensors.map(\.shape) == [[4096, 384], [4096, 24], [768, 2048], [768, 128]])
        let names = ["w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"]
        #expect(result[0].tensors.map(\.name) == names.map { "layers.12.experts.511.\($0)" })
        #expect(result[0].tensors.allSatisfy { $0.dtype == .uint8 })
        #expect(result[0].tensors.compactMap(\.data.first) == [11, 21, 31, 41])
        #expect(result[0].tensors.compactMap(\.data.last) == [12, 22, 32, 42])
        #expect(result[1].tensors.compactMap(\.data.first) == [10, 20, 30, 40])
        #expect(stream.bytesRead == 6_684_672)
        _ = try await stream.select(.decoder(12), ids: [0, 511])
        #expect(stream.bytesRead == 0)
        let mtp = try await stream.select(.mtp, ids: [511])
        try #require(mtp.map(\.id) == [511])
        #expect(mtp[0].tensors.compactMap(\.data.first) == [51, 61, 71, 81])
        #expect(mtp[0].tensors.compactMap(\.data.last) == [52, 62, 72, 82])
        #expect(stream.bytesRead == 3_342_336)
        _ = try await stream.select(.decoder(12), ids: [0])
        #expect(stream.bytesRead == 3_342_336)
        #expect(stream.residentBytes == 6_684_672)
        stream.close()
        try writeConflictingMTPQuantConfig(in: dir)
        let mismatch = #expect(throws: BasaltError.self) { try NemoChonkExpertSource(directory: dir) }
        guard case .modelConfigurationInvalid = mismatch else {
            Issue.record("Expected modelConfigurationInvalid for conflicting quantization_config, got \(String(describing: mismatch))")
            return
        }
    }

    @Test(.enabled(if: sparseFiles, "Requires sparse files"), arguments: ["mapping", "nonRouted", "axis", "quant", "missing"])
    func rejectsInvalidStack(_ fault: String) throws {
        let dir = try fixture(fault)
        #expect(throws: BasaltError.self) { try NemoChonkExpertSource(directory: dir) }
    }
}
