import BasaltCore
@testable import BasaltInference
import Testing

@Suite("Quant-aligned adapter admission")
struct W39QuantAlignedBoundaryTests {
    @Test(arguments: [QuantizationRecipe.loftq, .qpissa, .irQLoRA])
    func ranksBeforeAllocation(_ recipe: QuantizationRecipe) throws {
        let source = DetectedSourceCheckpoint(
            format: "dense:bf16", effectiveBPW: 16, totalBytes: 1024, requiresCanonicalDecode: false)
        var request = ModelConversionRequest(
            source: "org/src", outputId: "local/out", target: .affine(bits: 4, groupSize: 64),
            recipe: recipe.rawValue, stream: false)
        for rank in [Int.min, -1, 0, 257, Int.max] {
            request.loftqRank = rank
            #expect(throws: BasaltError.self) {
                try UniversalModelConverter.validateConversionRecipeAndMerge(request: request, detected: source)
            }
        }
        for rank in [1, 16, 256] {
            request.loftqRank = rank
            try UniversalModelConverter.validateConversionRecipeAndMerge(request: request, detected: source)
            let config = request.initialAdapterConfig(for: recipe)
            #expect(config.rank == rank)
            #expect(config.iterations == (recipe == .loftq ? 5 : 1))
        }
    }

    @Test
    func checkedLayerCountAndRelativeKey() throws {
        for index in [Int.min, -1, Int.max] {
            #expect(throws: WeightConverter.Failure.self) {
                _ = try WeightConverter.alignedLayer(of: "model.layers.\(index).self_attn.q_proj")
            }
        }
        for index in [0, 47, Int.max - 1] {
            let path = "model.language_model.layers.\(index).self_attn.o_proj"
            let layer = try #require(try WeightConverter.alignedLayer(of: path))
            #expect(layer.count == index + 1)
            #expect(layer.relative == "self_attn.o_proj")
            #expect(PEFTLoRAReader.layerRelative(path) == layer.relative)
        }
        let embedding = try WeightConverter.alignedLayer(of: "model.embed_tokens")
        #expect(embedding == nil)
    }
}
