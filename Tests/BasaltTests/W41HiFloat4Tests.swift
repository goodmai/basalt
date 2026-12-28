import Testing
@testable import BasaltCore

@Suite("HiFloat4 expert and CHALICE block accounting")
struct W41HiFloat4Tests {
    @Test(arguments: [false, true])
    func zeroExpertContributesItsWeight(first: Bool) throws {
        let samples = (0 ..< 32).map { Float(($0 * 13 + 19) % 31 - 15) / 8 }
        let zeros = [Float](repeating: 0, count: samples.count)
        let weights = first ? zeros + samples : samples + zeros
        let active = [Float](repeating: 1, count: samples.count)
        let silent = [Float](repeating: 3, count: samples.count)
        let reference = try FisherQuantHiFloat4Core.quantize2D(samples, rows: 1, columns: 32)
        try #require(reference.weightedMSE > 0)
        let plain = try FisherQuantHiFloat4Core.quantize3D(weights, experts: 2, rows: 1, columns: 32)
        let weighted = try FisherQuantHiFloat4Core.quantize3D(
            weights, experts: 2, rows: 1, columns: 32, fisher: first ? silent + active : active + silent
        )
        #expect(plain.weightedMSE == reference.weightedMSE / 2)
        #expect(weighted.weightedMSE == reference.weightedMSE / 4)
        #expect(plain.packedCodes == weighted.packedCodes)
        #expect(plain.group2ScalesFP16 == weighted.group2ScalesFP16)
        let decoded = try FisherQuantHiFloat4Core.dequantize(weighted)
        let referenceValues = try FisherQuantHiFloat4Core.dequantize(reference)
        #expect(decoded == (first ? zeros + referenceValues : referenceValues + zeros))
    }

    @Test(arguments: [[Float](), [1], [1, 2, 3], [1, -Float.infinity], [Float.nan, 1], [-1, 1]])
    func invalidWeightsDoNotProduceCodes(_ weights: [Float]) {
        let block = CHALICEQuantizerCore.quantizeBlockCoupled([1, 2], weights: weights)
        #expect(block.codes.isEmpty)
        #expect(CHALICEQuantizerCore.dequantizeBlock(block).isEmpty)
    }
}
