import Foundation
import Testing
@testable import BasaltCore

@Suite("Fractional bit widths in inspection reports")
struct W50FractionalWidthTests {
    private func shard(rate: Int, name: String = "gate") throws -> Data {
        try TFQ6ParsedShard.encodeShard(tensors: [
            TFQ6ShardTensorInput(
                name: name, geometry: .init(rows: 128, cols: 128),
                encoding: (rateX2: rate, a8Hadamard: false, snrDB: 10),
                payload: .init(scales: [0x3C00], words: [UInt32](repeating: 0, count: rate * 256)))
        ])
    }

    private func inspect(_ shards: [Data], rate: Int) async throws -> ModelInspector.Report {
        let dir = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let config = #"{"quantization":{"quant_method":"tfq6","rate_x2":\#(rate)}}"#
        try Data(config.utf8).write(to: dir.appending(component: "config.json"))
        for (index, data) in shards.enumerated() {
            try data.write(to: dir.appending(component: "model-\(index).tffp6"))
        }
        return await ModelInspector().inspect(modelIdOrPath: dir.path)
    }

    private func encodedWidth(_ report: ModelInspector.Report) throws -> Double? {
        let data = try JSONEncoder().encode(report)
        let fields = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        return fields["nominalBitsPerWeight"] as? Double
    }

    @Test(arguments: [1, 5, 7, 12])
    func tfq6Rate(_ rate: Int) async throws {
        let report = try await inspect([shard(rate: rate)], rate: rate)
        #expect(report.intact)
        #expect(report.detectedBitWidth == max(1, rate / 2))
        #expect(try encodedWidth(report) == Double(rate) / 2)
        let expected = rate.isMultiple(of: 2) ? "\(rate / 2)-bit" : "\(Double(rate) / 2)-bit"
        #expect(report.displayBitWidth == expected)
    }

    @Test func qtipKeepsDeclaredPrecision() throws {
        var scan = ModelInspector.ShardScan()
        scan.record("model.safetensors", .present(sizeBytes: 512, header: nil))
        let report = ModelInspector.Report(
            modelId: "test", path: "/test", scan: scan,
            config: ["qtip_quantization": ["bpw": 2.25]])
        #expect(report.intact)
        #expect(report.detectedBitWidth == 2)
        #expect(try encodedWidth(report) == 2.25)
        #expect(report.bitWidthDescription.hasPrefix("2.25-bit"))
        #expect(report.displayBitWidth == "2.25-bit")
    }

    @Test func tfq6RejectsContradictoryOrCorruptedRate() async throws {
        let valid = try shard(rate: 7)
        let mismatch = try await inspect([valid], rate: 6)
        #expect(!mismatch.intact)
        #expect(!mismatch.errors.isEmpty)
        var corrupted = valid
        let header = try valid.withUnsafeBytes { try TFQ6ShardHeader.parse(from: $0) }
        corrupted[Int(header.offMeta) + 72] = 4
        let wrongSpan = try await inspect([corrupted], rate: 4)
        #expect(!wrongSpan.intact)
        #expect(wrongSpan.shardFiles.first?.valid == false)
    }

    @Test func invalidConfigurationRate() {
        for rate in [true, 1.5, 0, 13, Int.max] as [Any] {
            var scan = ModelInspector.ShardScan()
            scan.record("model.safetensors", .present(sizeBytes: 128, header: nil))
            let report = ModelInspector.Report(
                modelId: "test", path: "/test", scan: scan,
                config: ["quantization": ["mode": "tfq6", "rate_x2": rate]])
            #expect(!report.intact)
            #expect(report.detectedBitWidth == 0)
        }
    }

    @Test func mixedRowRatesValidateOffsets() async throws {
        let input = TFQ6ShardTensorInput(
            name: "mixed", geometry: .init(rows: 256, cols: 128),
            encoding: (rateX2: 0, a8Hadamard: false, snrDB: 10),
            payload: .init(
                scales: [0x3C00, 0x3C00], words: [UInt32](repeating: 0, count: 12 * 256), rowBlockRates: [5, 7]))
        var data = try TFQ6ParsedShard.encodeShard(tensors: [input])
        let report = try await inspect([data], rate: 6)
        #expect(report.intact)
        #expect(report.bitWidthDescription.contains("2.5/3.5"))
        let parsed = try TFQ6ParsedShard.parse(data: data)
        let meta = try #require(parsed.metas.first)
        data[Int(meta.blockMetaOff)] = 13
        let bad = try await inspect([data], rate: 6)
        #expect(!bad.intact)
        #expect(bad.shardFiles.first?.valid == false)
    }

    @Test(arguments: [true, false]) func qtipBooleanIsInvalid(_ bpw: Bool) {
        var scan = ModelInspector.ShardScan()
        scan.record("model.safetensors", .present(sizeBytes: 512, header: nil))
        let report = ModelInspector.Report(
            modelId: "test", path: "/test", scan: scan,
            config: ["qtip_quantization": ["bpw": bpw]])
        #expect(!report.intact)
        #expect(report.detectedBitWidth == 0)
    }
}
