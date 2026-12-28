import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("D4S4 group reconstruction and sensitive vocabulary weights (#1803)")
struct W40D4S4EncoderTests {
    private func signal(_ index: Int) -> Float {
        if index.isMultiple(of: 64) { return index.isMultiple(of: 128) ? -6 : 5 }
        return Float((index * 47 + 13) % 97 - 48) / 58
    }

    private func bestError(_ block: ArraySlice<Float>, step: Float, table: [Int8]) -> Double {
        var sum = 0.0
        for base in stride(from: block.startIndex, to: block.endIndex, by: 4) {
            var best = Double.infinity
            for point in stride(from: 0, to: table.count, by: 4) {
                var cost = 0.0
                for i in 0 ..< 4 {
                    let delta = Double(block[base + i]) - Double(step) * Double(table[point + i])
                    cost += delta * delta
                }
                best = min(best, cost)
            }
            sum += best
        }
        return sum
    }

    @Test(arguments: [Float(0.5), 1])
    func allSixteenStepsMatchExhaustiveReference(outlierScale: Float) throws {
        let input = (0 ..< 256).map { signal($0) * ($0.isMultiple(of: 64) ? outlierScale : 1) }
        let encoded = try D4S4MathCore.quantizeRows(input, rows: 2, columns: 128)
        let actual = try D4S4MathCore.dequantizeRows(encoded)
        var oldError = 0.0
        var newError = 0.0
        for group in 0 ..< 4 {
            let range = (group * 64) ..< (group * 64 + 64)
            let block = input[range]
            let row = encoded.rowScales[group / 2]
            let errors = encoded.ladder.map { bestError(block, step: row * $0, table: encoded.table) }
            let optimum = try #require(errors.min())
            let observed = zip(block, actual[range]).reduce(0.0) { sum, pair in
                let delta = Double(pair.0) - Double(pair.1)
                return sum + delta * delta
            }
            #expect(abs(observed - optimum) < 1e-5)
            let ratio = try #require(block.map(abs).max()) / (6 * outlierScale)
            let rung = try #require(encoded.ladder.min { abs($0 - ratio) < abs($1 - ratio) })
            oldError += bestError(block, step: 3 * outlierScale * rung, table: encoded.table)
            newError += observed
        }
        #expect(newError <= oldError + 1e-5)
        guard outlierScale == 0.5 else { return }
        #expect(newError < 0.4 * oldError)
        let dot = zip(input, actual).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let norm = { (x: [Float]) in x.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot() }
        #expect(dot / (norm(input) * norm(actual)) > 0.90)
    }

    @Test
    func centeredEncodingAndLegacyPayload() throws {
        let signal = (0 ..< 128).map { self.signal($0) }
        let encoded = try D4S4MathCore.quantizeRows(signal, rows: 1, columns: 128)
        let table = encoded.table
        try #require(table.count == 1024)
        let points = stride(from: 0, to: table.count, by: 4).map {
            SIMD4<Int8>(table[$0], table[$0 + 1], table[$0 + 2], table[$0 + 3])
        }
        #expect(Set(points).count == 256)
        #expect(points.first == .zero)
        for lane in 0 ..< 4 {
            #expect(points[169...].reduce(0) { $0 + Int($1[lane]) } == 0)
            let power = points[169...].reduce(0) { $0 + Int($1[lane]) * Int($1[lane]) }
            #expect(abs(Double(power) - 217.5) <= 7)
        }
        let legacy = D4S4MathCore.canonicalCodebook()
        let oldPayload = D4S4Payload(
            codes: [UInt8](repeating: 255, count: 32), rowScales: [1], ladderIndices: [0],
            ladder: [Float](repeating: 1, count: 16), table: legacy, shape: encoded.shape)
        let decoded = try D4S4MathCore.dequantizeRows(oldPayload)
        #expect(legacy != table)
        #expect(Array(decoded.prefix(4)) == [1, -2, -2, 1])
    }

    @Test
    func canonicalShellRangesAndZeroTie() throws {
        var values = [Float](repeating: 0, count: 256)
        values[129] = Float.greatestFiniteMagnitude
        values[130] = Float.leastNonzeroMagnitude
        let result = try D4S4MathCore.quantizeRows(values, rows: 2, columns: 128)
        let table = result.table
        let ends = [1, 25, 49, 145, 169, 256]
        try #require(table.count == 1024)
        for i in 0 ..< 256 {
            let shell = try #require(ends.firstIndex(where: { i < $0 }))
            let norm = table[(i * 4) ..< (i * 4 + 4)].reduce(0) { $0 + Int($1) * Int($1) }
            #expect(norm == 2 * shell)
        }
        let decoded = try D4S4MathCore.dequantizeRows(result)
        #expect(result.codes.prefix(32).allSatisfy { $0 == 0 })
        #expect(result.ladderIndices[0] == 0)
        #expect(decoded.allSatisfy { $0.isFinite })
        #expect(decoded[129] > 0)
    }
}

@Suite("D4S4 vocabulary preservation (#1803)", .serialized)
struct W40D4S4VocabularyTests {
    @Test(arguments: [true, false])
    func tokenTablesStayDense(tied: Bool) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("d4s4-vocabulary")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(component: "source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: false)
        let config: [String: Any] = ["model_type": "qwen3", "tie_word_embeddings": tied]
        try JSONSerialization.data(withJSONObject: config).write(to: source.appending(component: "config.json"))
        let table = MLXArray((0 ..< 512).map { Float($0 % 81) / 17 }, [4, 128]).asType(.bfloat16)
        let keys = tied ? ["model.embed_tokens"] : ["model.embed_tokens", "lm_head"]
        let projection = "model.layers.0.mlp.up_proj"
        var raw = Dictionary(uniqueKeysWithValues: keys.map { ($0 + ".weight", table) })
        raw[projection + ".weight"] = table
        try save(arrays: raw, url: source.appending(component: "model.safetensors"))
        let output = root.appending(component: "target")
        let request = ModelConversionRequest(source: source.path, outputId: "local/d4", target: .d4s4)
        _ = try await UzuD4S4Converter.convertDirectory(
            request: request, sourceURL: source, outputURL: output, onProgress: { _ in })
        let shards = try SafetensorsIndexResolver.resolve(in: output).shardURLs
        try #require(shards.count == 1)
        let (stored, metadata) = try loadArraysAndMetadata(url: shards[0])
        let specs = try UzuCheckpointConfigDetector.parseMetadataSpecs(metadata)
        #expect(Set(specs.keys) == [projection])
        #expect(stored[projection + ".codes"]?.shape == [4, 32])
        for path in keys {
            let dense = try #require(stored[path + ".weight"])
            #expect(dense.dtype == .bfloat16)
            #expect(dense.asArray(Float.self) == table.asArray(Float.self))
            #expect(stored[path + ".codes"] == nil)
        }
        #expect((stored["lm_head.weight"] == nil) == tied)
    }
}
