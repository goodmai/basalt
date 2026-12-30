@testable import BasaltCore
import Foundation
import Testing

@Suite("Native model facets and RAM estimates")
struct W50PackedFacetTests {
    @Test("Packed scope and physical rates override stale repo names", arguments: [
        ("nf4", 4.0), ("tfq6", 3.5), ("strata-sk", 3.0), ("qtip", 2.5), ("q4_k", 4.0), ("d4s4", 2.0),
    ])
    func rates(format: String, width: Double) throws {
        let config: [String: Any] = ["text_config": Self.manifest(format)]
        let rate = try #require(ModelFitAnalyzer.packedRateDescriptor(from: config))
        let id = "org/model-1B-8bit"
        let facets = ModelFacetExtractor.extract(id: id, config: config)
        #expect(facets.quantization == format)
        #expect(facets.bitWidth == width)
        #expect(!ModelFilterMatcher.matches(facets, query: ModelFilterQuery(quantizations: ["8bit"])))
        let expected = Int64((1_000_000_000 * rate.bytesPerWeight * 1.2).rounded())
        #expect(facets.estimatedRequiredRAMBytes == expected)
        let actual = ModelFacetExtractor.extract(id: id, config: config, metadata: ModelFacetMetadata(sizeBytes: 1000))
        #expect(actual.estimatedRequiredRAMBytes == 1150)
    }

    @Test("Conflicts and bad rates stay unknown through the local cache JSON round trip")
    func rejectMixedOrInvalid() throws {
        var conflict = Self.manifest("d4s4")
        conflict["text_config"] = Self.manifest("q4_k")
        let configs: [[String: Any]] = [
            conflict,
            ["quantization_config": ["quant_method": "nf4", "bits": 8] as [String: Any]],
            ["qtip_quantization": ["bpw": 64.0]],
            ["gguf_quantization": ["layer": ["type": "bad"]]],
        ]
        for config in configs {
            let id = "org/model-8bit"
            let facets = ModelFacetExtractor.extract(id: id, config: config)
            let local = LocalCachedModel(id: id, sizeBytes: 1024, sizeHuman: "1 KiB", modifiedAt: nil, path: "", facets: facets)
            let data = try JSONEncoder().encode(local)
            let restored = try JSONDecoder().decode(LocalCachedModel.self, from: data)
            for view in [facets, local.facets, restored.facets] {
                #expect(view.quantization == nil)
                #expect(view.quantizationAliases.isEmpty)
                #expect(view.bitWidth == nil)
            }
        }
    }

    @Test("Stale hub tags cannot override packed format scope")
    func staleTags() throws {
        var config = Self.manifest("q4_k")
        let tags = ["8bit", "bf16", "mxfp8", "text-generation"]
        let stale = ModelFilterQuery(quantizations: ["8bit", "bf16", "mxfp8"])
        let model = ModelFacetExtractor.extract(id: "org/test", tags: tags, config: config)
        #expect(model.tags == tags)
        #expect(!ModelFilterMatcher.matches(model, query: stale))
        config["text_config"] = Self.manifest("d4s4")
        let conflict = ModelFacetExtractor.extract(id: "org/test", tags: tags, config: config)
        #expect(!ModelFilterMatcher.matches(conflict, query: stale))
        let remote = ModelFacetExtractor.extract(id: "org/test", tags: tags)
        #expect(ModelFilterMatcher.matches(remote, query: stale))
    }

    @Test("Local packed rate survives a zero-size cache round trip")
    func roundTripRate() throws {
        let id = "org/model-1B-8bit"
        let facets = ModelFacetExtractor.extract(id: id, config: Self.manifest("q4_k"))
        let local = LocalCachedModel(id: id, sizeBytes: 0, sizeHuman: "", modifiedAt: nil, path: "", facets: facets)
        let data = try JSONEncoder().encode(local)
        let restored = try JSONDecoder().decode(LocalCachedModel.self, from: data)
        #expect(restored.facets.bitWidth == 4)
        #expect(restored.facets.estimatedRequiredRAMBytes == 675_000_000)
    }

    private static func manifest(_ format: String) -> [String: Any] {
        switch format {
        case "nf4": ["quantization_config": ["quant_method": "nf4", "block_size": 64] as [String: Any]]
        case "tfq6": ["quantization": ["quant_method": "tfq6", "rate_x2": 7] as [String: Any]]
        case "strata-sk": ["quantization": ["quant_method": "strata-sk", "bpw": 3.0] as [String: Any]]
        case "qtip": ["qtip_quantization": ["bpw": 2.5]]
        case "q4_k": ["gguf_quantization": ["layer": ["type": "q4K"]]]
        default: ["quantization": ["quant_method": "d4s4", "bits": 2] as [String: Any]]
        }
    }
}
