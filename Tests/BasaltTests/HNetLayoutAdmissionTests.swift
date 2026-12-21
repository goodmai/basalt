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

    @Test("Cartesia L layouts use no MLP at byte depth and 16 heads in the trunk", arguments: [
        #"{"arch_layout":["m4",["T22"],"m4"],"d_model":[1024,1536],"d_intermediate":[0,4096],"attn_cfg":{"num_heads":[16,16]}}"#,
        #"{"arch_layout":["m4",["T1m4",["T26"],"m4T1"],"m4"],"d_model":[1024,1024,1536],"d_intermediate":[0,2816,4096],"attn_cfg":{"num_heads":[16,16,16]}}"#
    ])
    func cartesiaLayouts(_ json: String) throws {
        let config = try JSONDecoder().decode(HNetConfiguration.self, from: Data(json.utf8)).validated()
        #expect(config.dIntermediate[0] == 0)
        #expect(config.numHeads == Array(repeating: 16, count: config.stages + 1))
        #expect(config.numKVHeads == config.numHeads)
        let saved = try JSONEncoder().encode(config)
        #expect(try JSONDecoder().decode(HNetConfiguration.self, from: saved).validated() == config)
    }

    @Test func cartesiaNestedFieldsAndFlatOverrides() throws {
        let nested = #"{"ssm_cfg":{"d_conv":7},"attn_cfg":{"num_heads":[4,8],"num_kv_heads":[2,4]},"tie_embeddings":true}"#
        let config = try JSONDecoder().decode(HNetConfiguration.self, from: Data(nested.utf8)).validated()
        #expect(config.dConv == 7)
        #expect(config.numKVHeads == [2, 4])
        #expect(config.tieWordEmbeddings)
        let flat = """
        {"ssm_cfg":{"d_conv":7},"attn_cfg":{"num_heads":[4,8],"num_kv_heads":[2,4]},"tie_embeddings":true,
         "d_conv":3,"num_heads":[8,16],"num_key_value_heads":[4,8],"tie_word_embeddings":false}
        """
        let overridden = try JSONDecoder().decode(HNetConfiguration.self, from: Data(flat.utf8)).validated()
        #expect(overridden.dConv == 3)
        #expect(overridden.numHeads == [8, 16])
        #expect(overridden.numKVHeads == [4, 8])
        #expect(overridden.tieWordEmbeddings == false)
        for invalid in [#"{"tie_embeddings":"false"}"#, #"{"attn_cfg":[]}"#] {
            #expect(throws: DecodingError.self) {
                try JSONDecoder().decode(HNetConfiguration.self, from: Data(invalid.utf8))
            }
        }
        let badConv = Data(#"{"ssm_cfg":{"d_conv":0}}"#.utf8)
        let rejected = try JSONDecoder().decode(HNetConfiguration.self, from: badConv)
        #expect(throws: BasaltError.self) { try rejected.validated() }
    }

    @Test func optionalSectionsAndInvalidExplicitCounts() throws {
        let optional = Data(#"{"ssm_cfg":null,"attn_cfg":null}"#.utf8)
        let config = try JSONDecoder().decode(HNetConfiguration.self, from: optional)
        #expect(try config.validated() == HNetConfiguration())
        for raw in ["[]", "[0,0]", "[4,-1]"] {
            let json = "{\"num_heads\":\(raw),\"attn_cfg\":{\"num_heads\":[4,8]}}"
            let invalid = try JSONDecoder().decode(HNetConfiguration.self, from: Data(json.utf8))
            #expect(throws: BasaltError.self) { try invalid.validated() }
        }
    }

    @Test func zeroIntermediateRequiresOnlyLowercaseMAtThatDepth() throws {
        var config = HNetConfiguration(dIntermediate: [0, 64], archLayout: ["m1", "T1"])
        _ = try config.validated()
        for layout in [["m0", "T1"], ["T1m1", "T1"], ["m1", "T1", "m1T1"], ["M1", "T1"], ["t1", "T1"]] {
            config.archLayout = layout
            #expect(throws: BasaltError.self) { try config.validated() }
        }
        config.archLayout = ["m1", "T1"]
        for widths in [[0, 0], [-1, 64], [Int.max, 64]] {
            config.dIntermediate = widths
            #expect(throws: BasaltError.self) { try config.validated() }
        }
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
