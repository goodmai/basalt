import BasaltCore
import Foundation
import Testing

extension TFQ6ConformanceTests {
    private struct Reference: Decodable {
        let shards: [String: Shard]
        let gemm_cases: [GEMM]

        struct Shard: Decodable {
            let bytes: Int
            let tensors: [Tensor]
        }

        struct Tensor: Decodable {
            let name: String
            let orig_R, orig_C, rate_x2, flags: Int
            let w_f32_xxh64: String
            let l2_norm_f64: Double
        }

        struct GEMM: Decodable {
            let shard, tensor, x_file: String
            let M, orig_R, orig_C: Int
            let a16_xxh64, a8_xxh64: String
            let a16_l2_f64, a8_l2_f64, a8_vs_a16_cos: Double
        }
    }

    private func fixture(_ name: String) throws -> Data {
        let base = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        return try Data(contentsOf: base.appending(path: "Fixtures/golden/TFP6").appending(component: name))
    }

    private func matrix(_ shard: TFQ6ParsedShard, at index: Int) -> TFQ6RefMatrix {
        let meta = shard.metas[index]
        let rows = Int(meta.rows), cols = Int(meta.cols)
        let rates = shard.rowBlockMetas[index]?.rates.map(Int.init)
            ?? Array(repeating: Int(meta.rateX2), count: rows / 128)
        let start = Int(meta.wordOff), scaleStart = Int(meta.scOff)
        let suStart = Int(meta.suOff), svStart = Int(meta.svOff)
        return TFQ6RefMatrix(
            words: Array(shard.words[start ..< start + Int(meta.wordCount)]),
            scales: Array(shard.scales[scaleStart ..< scaleStart + (rows / 128) * (cols / 128)]),
            shape: .init(rows: rows, cols: cols, origRows: meta.effectiveOrigRows, origCols: meta.effectiveOrigCols),
            rowBlockRates: rates,
            equilibration: .init(
                su: meta.hasSU ? Array(shard.suSv[suStart ..< suStart + cols]) : nil,
                sv: meta.hasSV ? Array(shard.suSv[svStart ..< svStart + rows]) : nil
            )
        )
    }

    private func verify(_ values: [Float], hash: String, norm: Double, tolerance: Double) throws {
        let expected = try #require(UInt64(hash.dropFirst(2), radix: 16))
        let checksum = values.withUnsafeBytes { TFQ6XXH64.hash($0) }
        #expect(checksum == expected)
        #expect(abs(l2Norm(values) - norm) < tolerance)
    }

    private func l2Norm(_ values: [Float]) -> Double {
        values.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
    }

    @Test("Official TFP6 weights match the complete reference matrices", arguments: [
        "uniform_rates.tffp6", "mixed_susv_a8.tffp6", "moe_sample.tffp6",
    ])
    func officialZigConformanceVectors(_ file: String) throws {
        let reference = try JSONDecoder().decode(Reference.self, from: fixture("EXPECTED.json"))
        let expected = try #require(reference.shards[file])
        let data = try fixture(file)
        try #require(data.count == expected.bytes)
        let shard = try TFQ6ParsedShard.parse(data: data, verifyChecksums: true)
        try #require(!expected.tensors.isEmpty && shard.metas.count == expected.tensors.count)
        for (index, tensor) in expected.tensors.enumerated() {
            let meta = shard.metas[index]
            #expect(meta.name == tensor.name)
            #expect(meta.effectiveOrigRows == tensor.orig_R)
            #expect(meta.effectiveOrigCols == tensor.orig_C)
            #expect(Int(meta.rateX2) == tensor.rate_x2)
            #expect(Int(meta.flags) == tensor.flags)
            let values = try TFQ6ReferenceMath.dequantizeMatrixF32(matrix(shard, at: index))
            try verify(values, hash: tensor.w_f32_xxh64, norm: tensor.l2_norm_f64, tolerance: 1e-6)
        }
    }

    @Test("Official TFP6 mixed GEMM matches the A16 and A8 references")
    func officialMixedGEMM() throws {
        let reference = try JSONDecoder().decode(Reference.self, from: fixture("EXPECTED.json"))
        try #require(reference.gemm_cases.count == 1)
        let sample = try #require(reference.gemm_cases.first)
        let shard = try TFQ6ParsedShard.parse(data: fixture(sample.shard), verifyChecksums: true)
        let index = try #require(shard.metas.firstIndex { $0.name == sample.tensor })
        let weights = matrix(shard, at: index)
        try #require(sample.M == 4 && sample.orig_R == weights.origRows && sample.orig_C == weights.origCols)
        let bytes = try fixture(sample.x_file)
        try #require(bytes.count == sample.M * weights.origCols * MemoryLayout<Float>.size)
        let x = bytes.withUnsafeBytes { raw in
            stride(from: 0, to: raw.count, by: 4).map { offset in
                Float(bitPattern: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self).littleEndian)
            }
        }
        let a16 = try TFQ6ReferenceMath.gemmA16Reference(x: x, m: sample.M, matrix: weights)
        let a8 = try TFQ6ReferenceMath.gemmA8Reference(x: x, m: sample.M, matrix: weights)
        try verify(a16, hash: sample.a16_xxh64, norm: sample.a16_l2_f64, tolerance: 1e-4)
        try verify(a8, hash: sample.a8_xxh64, norm: sample.a8_l2_f64, tolerance: 1e-4)
        let dot = zip(a16, a8).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        #expect(abs(dot / (l2Norm(a16) * l2Norm(a8)) - sample.a8_vs_a16_cos) < 1e-5)
    }
}
