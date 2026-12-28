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

    @Test(arguments: [1, 15, 16, 63, 64, 65, 127, 256, 2048])
    func packedResultMatchesScalarFisher(_ columns: Int) throws {
        var samples = [Float]()
        for i in 0 ..< 6 * columns {
            let v = Float((i * 43 + 77) % 211 - 105) / 64
            samples.append(i % 97 < 17 ? 0 : v)
        }
        let unit = [Float](repeating: 1, count: samples.count)
        let result = try FisherQuantHiFloat4Core.quantize3D(samples, experts: 2, rows: 3, columns: columns)
        let scalar = try FisherQuantHiFloat4Core.quantize3D(
            samples, experts: 2, rows: 3, columns: columns, fisher: unit
        )
        #expect(result == scalar)
    }

    @Test
    func scaleMatchesScalarAtMidpointsAndGridBoundaries() throws {
        let ties = SIMD16<Float>(0, -0.25, 0.75, -1.25, 1.75, -2.5, 3.5, -5, 6, 0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5)
        for exponent in -20 ... 2 {
            for mantissa in 8 ... 15 {
                let scale = Float(sign: .plus, exponent: exponent, significand: Float(mantissa) / 8)
                for testScale in [scale.nextDown, scale, scale.nextUp] {
                    let block = ties * testScale
                    let raw = Float(Double(block.max()) / 6)
                    let scalar = CHALICEQuantizerCore.quantizeBlockCoupled((0 ..< 16).map { block[$0] })
                    let expected = raw < 1e-6 ? raw : scalar.storedScale * scalar.globalScale
                    try #require(CHALICEQuantizerCore.hiFloat4Scale(block).bitPattern == expected.bitPattern)
                }
            }
        }
    }
}
