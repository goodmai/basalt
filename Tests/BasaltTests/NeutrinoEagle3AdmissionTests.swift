import BasaltCore
import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("EAGLE-3 input boundaries")
struct NeutrinoEagle3AdmissionTests {
    private static let shape = NeutrinoEagle3ModelShape(vocabSize: 64, hiddenSize: 32, numLayers: 1)

    @Test func rejectsExtremeDefaultsAndProjectionWidthsBeforeAllocating() {
        let header = NeutrinoEagle3Header(vocabSize: 64, hiddenSize: Int.max)
        #expect(throws: NeutrinoEagle3Error.self) { try header.validated() }
        let huge = NeutrinoEagle3ModelShape(vocabSize: 64, hiddenSize: 32, numLayers: Int.max)
        #expect(throws: NeutrinoEagle3Error.self) { try NeutrinoEagle3Header(shape: huge).validated() }
        for heads in [Int.max, Int(Int32.max)] {
            let config = NeutrinoEagle3AttentionConfig(
                numAttentionHeads: heads, numKeyValueHeads: 1, headDim: 2, layerWindows: [3]
            )
            let invalid = NeutrinoEagle3Header(shape: Self.shape, attention: config)
            #expect(throws: NeutrinoEagle3Error.self) { try invalid.validated() }
        }
        let wide = NeutrinoEagle3ModelShape(vocabSize: 64, hiddenSize: 65_536)
        let taps = NeutrinoEagle3AttentionConfig(targetLayerIds: Array(0 ..< 32_768))
        #expect(throws: NeutrinoEagle3Error.self) { try NeutrinoEagle3Header(shape: wide, attention: taps).validated() }
    }

    @Test func checksTapCountAndShapeBeforeFusion() throws {
        let single = NeutrinoEagle3AttentionConfig(
            numAttentionHeads: 2, numKeyValueHeads: 1, headDim: 16, layerWindows: [3], targetLayerIds: [1]
        )
        let singleHead = try NeutrinoEagle3DraftHead(header: .init(shape: Self.shape, attention: single))
        #expect(throws: NeutrinoEagle3Error.self) { try singleHead.fuseTargetTaps([MLXArray(0)]) }
        let head = try NeutrinoEagle3DraftHead(header: .init(shape: Self.shape))
        let tap = MLXArray.ones([1, 3, 32])
        #expect(throws: NeutrinoEagle3Error.self) { try head.fuseTargetTaps([tap]) }
        #expect(throws: NeutrinoEagle3Error.self) { try head.fuseTargetTaps([tap, tap, tap, MLXArray(1)]) }
        #expect(try singleHead.fuseTargetTaps([tap]).shape == [1, 3, 32])
    }

    @Test func chunkedSlidingAttentionPreservesEachWindow() throws {
        let config = NeutrinoEagle3AttentionConfig(
            numAttentionHeads: 2, numKeyValueHeads: 1, headDim: 16, layerWindows: [3]
        )
        let head = try NeutrinoEagle3DraftHead(header: .init(shape: Self.shape, attention: config))
        let x = MLXRandom.normal([1, 9, 32], key: MLXRandom.key(1783))
        func run(_ lengths: [Int]) -> MLXArray {
            let cache = KVCacheSimple()
            var offset = 0
            let outputs = lengths.map { length in
                let block = x[0..., offset ..< (offset + length), 0...]
                offset += length
                return head.stepHidden(hiddenState: block, tokenEmbedding: block, caches: [cache])
            }
            return MLX.concatenated(outputs, axis: 1)
        }
        let reference = run(Array(repeating: 1, count: 9))
        for lengths in [[9], [3, 2, 4], [2, 7]] {
            let actual = run(lengths)
            #expect(MLX.abs(reference - actual).max().item(Float.self) < 1e-4)
        }
    }
}
