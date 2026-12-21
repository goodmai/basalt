import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("H-Net layout and allocation admission (#1636)")
struct HNetLayoutAdmissionTests {
    @Test(arguments: [
        ["m\(Int.max)", "T1"],
        ["m4096m1", "T1"],
        ["m2048", "T1"],
        ["m1", "T4095", "m1"],
        ["m1", "T" + String(repeating: "9", count: 48)]
    ])
    func invalidLayoutIsRefusedWithoutExpansion(_ layout: [String]) {
        let config = HNetConfiguration(archLayout: layout)
        #expect(throws: BasaltError.self) { try config.validated() }
    }

    @Test func mirroredAndExplicitBoundaries() throws {
        for layout in [["m2047", "T2"], ["m2048", "T1", "m2047"]] {
            let config = try HNetConfiguration(archLayout: layout).validated()
            #expect(config.archLayout == layout)
        }
        let two = try HNetConfiguration(stages: 2, archLayout: ["m1023", "m1024", "T2"]).validated()
        #expect(two.decoderLayout(at: 1) == two.encoderLayout(at: 1))
        var excess = two
        excess.archLayout[2] = "T3"
        #expect(throws: BasaltError.self) { try excess.validated() }
    }

    @Test func oversizedAxesAndMatrices() throws {
        var config = HNetConfiguration(dModel: [32, 64])
        config.dIntermediate[1] = Int.max
        #expect(throws: BasaltError.self) { try config.validated() }
        config.dIntermediate[1] = 4_194_305
        #expect(throws: BasaltError.self) { try config.validated() }
        config.dIntermediate[1] = 4_194_304
        _ = try config.validated()
        config.dConv = 1025
        #expect(throws: BasaltError.self) { try config.validated() }
        config.dConv = 1024
        _ = try config.validated()
        config.dConv = Int.max
        #expect(throws: BasaltError.self) { try config.validated() }
    }

    @Test func tokenTableHasItsOwnBudget() throws {
        var config = HNetConfiguration(dModel: [4096, 4096], vocabSize: 262_144)
        config.isByteLevel = false
        _ = try config.validated()
        config.vocabSize = 524_288
        #expect(throws: BasaltError.self) { try config.validated() }
        config.vocabSize = Int.max
        let decoded = try JSONDecoder().decode(HNetConfiguration.self, from: JSONEncoder().encode(config))
        #expect(throws: BasaltError.self) { try decoded.validated() }
    }

    @Test func checkEachLayerAtItsActualDepth() throws {
        var config = HNetConfiguration(dModel: [16_384, 32], dIntermediate: [64, 64], archLayout: ["T1", "T1", "T1"])
        _ = try config.validated()
        config.archLayout[2] = "m1"
        #expect(throws: BasaltError.self) { try config.validated() }
        config.archLayout = ["T1", "T1"]
        config.dConv = 1025
        _ = try config.validated()
        config.dModel[0] = 32_768
        #expect(throws: BasaltError.self) { try config.validated() }
    }
}

@Suite("H-Net constructor admission (#1636)")
struct HNetConstructorAdmissionTests {
    @Test func invalidDimensionsNeverReachModelOrCacheAllocation() throws {
        let config = HNetConfiguration(archLayout: ["m\(Int.max)", "T1"])
        let json = try JSONEncoder().encode(config)
        #expect(throws: BasaltError.self) { try HNetModel(config) }
        #expect(throws: BasaltError.self) { try HNetModel(configurationData: json) }
        #expect(throws: BasaltError.self) { try HNetCache(configuration: config) }
        let empty = HNetConfiguration(dModel: [])
        #expect(throws: BasaltError.self) { try HNetModel(empty) }
        #expect(throws: BasaltError.self) { try HNetCache(configuration: empty) }
    }
}
