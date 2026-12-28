import BasaltCore
@testable import BasaltInference
import Foundation
import Testing

@Suite("Neutrino geometry and expert metadata bounds")
struct NeutrinoGeometryBoundsTests {
    private typealias Geometry = Inkling2NeutrinoGeometry

    @Test("Geometry rejects inverted or unrepresentable schedules before indexing or allocating taps")
    func malformedGeometry() throws {
        for (layers, start, end, passes) in [
            (24, 6, 4, 3), (24, 6, Int.min, 3), (24, Int.min, 18, 3),
            (24, 6, 18, Int.max), (24, 6, 18, Int.min), (Int.max, 6, 18, 3),
            (Int(Int32.max), 6, 18, 2), (24, 6, 7, 65_537),
        ] {
            let geometry = Geometry(
                numLayers: layers, hiddenSize: 2_304, loopCoreStart: start, loopCoreEnd: end,
                loopPasses: passes, numExperts: 128
            )
            #expect(geometry.coreRange.isEmpty)
            #expect(geometry.coreExitLayer == -1)
            #expect(geometry.totalVisits == 0)
            #expect(geometry.coreExitTapVisits.isEmpty)
            #expect(geometry.fourTapVisitIds.isEmpty)
            #expect(throws: Inkling2NeutrinoRuntimeError.self) { _ = try geometry.validated() }
            #expect(throws: Inkling2NeutrinoRuntimeError.self) { _ = try Inkling2NeutrinoFourTapCollector(geometry: geometry) }
            let bytes = try JSONEncoder().encode(geometry)
            #expect(throws: DecodingError.self) { _ = try JSONDecoder().decode(Geometry.self, from: bytes) }
        }
    }

    @Test("Valid loop schedules survive Codable and retain their distinct final norm tap")
    func validGeometry() throws {
        let model = Geometry.neutrino2
        let restored = try JSONDecoder().decode(Geometry.self, from: JSONEncoder().encode(model))
        #expect(restored == model)
        #expect(restored.coreRange == 6 ..< 18)
        #expect(restored.coreExitLayer == 17)
        let collector = try Inkling2NeutrinoFourTapCollector(geometry: restored)
        #expect(collector.tapVisitIds == [17, 29, 41, 48])

        let limit = Geometry(
            numLayers: Int(Int32.max), hiddenSize: 1, loopCoreStart: 0,
            loopCoreEnd: 1, loopPasses: 1, numExperts: 0
        )
        #expect(try limit.validated().fourTapVisitIds == [0, Int(Int32.max)])
    }

    @Test("VQ metadata validates dimensions before multiplying the number of records")
    func expertMetadata() throws {
        let inputs = 32
        let stride = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: inputs, stepBits: 4)
        let words: [UInt32] = [0, 0, UInt32(stride), 4]
        let payload = UInt64(2 * stride)
        for (experts, outputs) in [(Int.max, 2), (0, 2), (1, 0), (1, -1), (1, Int.max)] {
            let error = try #require(throws: NeutrinoFV51Error.self) {
                try NeutrinoFV51MetalKernels.validateVQMoEMeta(
                    words, numExperts: experts, geometry: .init(outFeatures: outputs, inFeatures: inputs), payloadBytes: payload
                )
            }
            guard case .invalidDimensions = error else {
                Issue.record("Unexpected VQ metadata error \\(error)")
                continue
            }
        }
        try NeutrinoFV51MetalKernels.validateVQMoEMeta(
            words, numExperts: 1, geometry: .init(outFeatures: 2, inFeatures: inputs), payloadBytes: payload
        )
    }
}
