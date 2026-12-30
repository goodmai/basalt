import BasaltCore
import MLX
import Testing
@testable import BasaltInference

@Suite
struct W50SimReadySequenceTests {
    private static func longScene() -> SimReadySceneManifest {
        let parts = (0 ..< 20).map { index in
            SimReadyPrimNode(
                primPath: "/Rack/Box\(index)", partIndex: index, primitiveHint: .box,
                sizeMeters: SIMD3(0.10, 0.15, 0.20), centerMeters: SIMD3(Double(index) * 0.2, 0, 0.1)
            ).withPhysics(massKg: 1.0, material: nil)
        }
        return SimReadySceneManifest(
            assetID: "rack", upAxis: .z, metersPerUnit: 1, parts: parts, joints: [], sourceFileBytes: [:]
        )
    }

    @Test
    func fullProgramSurvivesDefaultTokenizerAndBatch() throws {
        let scene = Self.longScene()
        let bundle = try SimReadyScultaCompiler.compile(scene)
        let expected = [SimReadyScultaTokenizer.bosTokenID]
            + bundle.scultaSource.utf8.map(Int32.init) + [SimReadyScultaTokenizer.eosTokenID]
        try #require(expected.count > 512)
        let sample = try SimReadyScultaSample.from(manifest: scene)
        let batcher = try SimReadyScultaBatcher(batchSize: 1)
        let batch = try #require(try batcher.makeBatches(from: [sample]).first)
        #expect(try SimReadyScultaTokenizer.encode(bundle) == expected)
        #expect(sample.tokenIDs == expected)
        #expect(batch.sequenceLengths == [expected.count - 1])
        #expect(batch.inputTokens.asArray(Int32.self) == Array(expected.dropLast()))
        #expect(batch.targetTokens.asArray(Int32.self) == Array(expected.dropFirst()))
    }

    @Test
    func rejectsPartialProgramsAndMissingFinalTargets() throws {
        let scene = Self.longScene()
        let bundle = try SimReadyScultaCompiler.compile(scene)
        let count = bundle.scultaSource.utf8.count + 2
        let sample = try SimReadyScultaSample.from(manifest: scene, maxTokens: count)
        #expect(sample.tokenIDs.count == count)
        #expect(throws: BasaltError.self) {
            _ = try SimReadyScultaSample.from(manifest: scene, maxTokens: count - 1)
        }
        let exact = try SimReadyScultaBatcher(batchSize: 1, maxSequenceLength: count - 1)
        let batch = try #require(try exact.makeBatches(from: [sample]).first)
        #expect(batch.targetTokens.asArray(Int32.self).last == SimReadyScultaTokenizer.eosTokenID)
        let short = try SimReadyScultaBatcher(batchSize: 1, maxSequenceLength: count - 2)
        #expect(throws: BasaltError.self) { _ = try short.makeBatches(from: [sample]) }
    }
}
