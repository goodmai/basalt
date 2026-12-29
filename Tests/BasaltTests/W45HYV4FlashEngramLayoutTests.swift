import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("W45HYV4FlashEngramLayoutTests", .serialized)
struct W45HYV4FlashEngramLayoutTests {
    private static let reference: [[Int32]] = [
        [
            2830949, 13581477, 20624193, 40456787, 41952891, 55261446, 68653796, 75437457,
            92544625, 101327843, 105973478, 117207364, 133671779, 143218576, 147512440, 158284440,
            10149889, 16349971, 24339919, 37702549, 47538397, 61000807, 61900347, 72714771,
            87826052, 97934379, 110058259, 116953633, 132380924, 138078754, 148656449, 157903821,
        ],
        [
            7045108, 17452995, 24108754, 37259974, 43140723, 52513761, 63568783, 82372195,
            87716093, 95971933, 104482715, 122133296, 127777264, 138523000, 147898534, 155911395,
            3364450, 17175372, 27674529, 31566734, 49094909, 52814748, 70146491, 75277623,
            89416121, 99316984, 105049287, 117077026, 133212266, 142814446, 153059773, 157807352,
        ],
        [
            1662073, 17929943, 23279198, 31720070, 51258157, 56758360, 62200006, 78738513,
            90443177, 100947750, 106570614, 115443753, 126624701, 134707038, 150753662, 160099435,
            3075207, 16553198, 23947186, 36649018, 49384234, 58957552, 71751184, 74265453,
            89057498, 100412272, 111800900, 120864398, 128852674, 143509499, 151486793, 155569827,
        ],
        [
            4357616, 18124917, 29157526, 32864173, 47992200, 55595582, 67909508, 78421648,
            82976839, 99380333, 108217241, 117540287, 123907794, 141945616, 144689868, 164203915,
            6949497, 18127011, 29133270, 31746375, 43988765, 57128064, 68329130, 81858193,
            89909364, 93264925, 112084498, 121988492, 129658320, 138550219, 153508608, 164207088,
        ],
    ]

    @Test
    func fourRealEngramTablesMatchHeaderShapesAndReferenceRows() throws {
        let config = try HYV4FlashConfiguration.decodeFlexible(from: Data(HYV4FlashTestFixtures.liveVLMJSON.utf8))
        let engram = try #require(config.engram)
        #expect(try JSONDecoder().decode(HYV4FlashEngramConfig.self, from: JSONEncoder().encode(engram)) == engram)
        let totals = [164_994_380, 164_999_008, 165_004_086, 165_008_942]
        #expect(HYV4FlashGeometryCore.engramResidentBytes(for: engram) == 126_721_231_872)
        for (i, layer) in [1, 11, 21, 31].enumerated() {
            var spec = HYV4FlashEngramHashSpec(engram: engram, layerZeroBasedIndex: layer)
            #expect(spec.totalRows == totals[i])
            #expect(spec.padTokenId == 120_002)
            #expect(spec.seed == 0)
            spec.configure(layer: layer, vocabularySize: 92_620)
            let indices = spec.computeFlatIndices(tokenIds: [1, 42], layerZeroBasedIndex: layer, padTokenId: 91_804)
            #expect(indices == Self.reference[i])
        }
    }

    @Test
    func residentEmbeddingBudgetMatchesGeneratedTables() throws {
        var engram = HYV4FlashEngramConfig()
        let config = try HYV4FlashConfiguration { $0.engram = engram }.validated()
        let counts = engram.zeroBasedLayerIDs.sorted().map {
            HYV4FlashEngramHashSpec(engram: engram, layerZeroBasedIndex: $0).totalRows
        }
        #expect(counts == [6396, 24084, 43758, 64794])
        let memory = HYV4FlashGeometryCore.kvCacheFootprint(for: config, contextTokens: 0, mmapEngram: false)
        #expect(memory.totalGPURAMBytes == Int64(counts.reduce(0, +)) * 96 * 2)
        #expect(HYV4FlashGeometryCore.kvCacheFootprint(for: config, contextTokens: 0).totalGPURAMBytes == 0)
        engram.vocabSizesPerHead = [10_312_000, 10_312_000]
        #expect(HYV4FlashGeometryCore.engramResidentBytes(for: engram, bytesPerElement: .max) == .max)
        engram.rawLayerIDs = []
        #expect(HYV4FlashGeometryCore.engramResidentBytes(for: engram) == 0)
    }

    @Test
    func seededNumpyIntegerStreamUsesLayerAndCompressedRange() {
        let wide = HYV4FlashEngramHashSpec.layerMultipliers(
            maxNgramSize: 3, layerZeroBasedIndex: 142, seed: 2_305_843_009_213_694_051, vocabularySize: 104_983
        )
        #expect(wide == [40_260_416_936_221, 52_942_554_560_211, 77_783_607_178_339])
        let narrow = HYV4FlashEngramHashSpec.layerMultipliers(
            maxNgramSize: 3, layerZeroBasedIndex: 31, vocabularySize: 2_147_483_648
        )
        #expect(narrow == [3_843_445_947, 1_256_299_463, 390_467_763])
    }

    @Test
    func reversedZeroBasedLayerOrderIsPreserved() throws {
        let json = """
        {"engram_layer_ids":[4,0],"one_based_layer_ids":false,"engram_n_head_per_ngram":2,
         "engram_layer_head_vocab_sizes":{"0":[[2,3],[5,7]],"4":[[11,13],[17,19]]},"engram_seed":123}
        """
        let data = Data(json.utf8)
        let config = try JSONDecoder().decode(HYV4FlashEngramConfig.self, from: data)
        let low = HYV4FlashEngramHashSpec(engram: config, layerZeroBasedIndex: 0)
        let high = HYV4FlashEngramHashSpec(engram: config, layerZeroBasedIndex: 4)
        #expect(low.headVocabSizes == [2, 3, 5, 7])
        #expect(high.headVocabSizes == [11, 13, 17, 19])
        #expect(low.seed == 123)
    }

    @Test(arguments: [
        #"{"2":[[2,3],[5,7]]}"#,
        #"{"2":[[2,3],[5,7]],"4":[[7,11,13],[17]]}"#,
        #"{"2":[[2,3],[5,7]],"4":[[7,11,13,17]]}"#,
    ])
    func incompleteOrdersCannotShiftAnotherLayer(_ map: String) {
        let json = """
        {"engram_layer_ids":[2,4],"engram_n_head_per_ngram":2,"engram_layer_head_vocab_sizes":\(map)}
        """
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(HYV4FlashEngramConfig.self, from: Data(json.utf8))
        }
    }

    @Test
    func invalidLayoutIsRejectedBeforeAllocation() {
        for ids in [[Int.min], [2, 2]] {
            let config = HYV4FlashConfiguration { $0.engram = HYV4FlashEngramConfig { $0.rawLayerIDs = ids } }
            #expect(throws: BasaltError.self) { _ = try config.validated() }
        }
        let oversized = HYV4FlashConfiguration {
            $0.engram = HYV4FlashEngramConfig { $0.vocabSizesPerHead = [Int(Int32.max), 1] }
        }
        #expect(throws: BasaltError.self) { _ = try oversized.validated() }
    }

    @Test
    func installingTheLookupTableRebindsHashRangeAndMasksPadResidual() throws {
        let cfg = HYV4FlashEngramConfig {
            $0.rawLayerIDs = [2]
            $0.vocabSizesPerHead = [11, 13, 17, 19]
            $0.nHeadPerNgram = 2
            $0.nEmbedPerNgram = 16
            $0.padTokenID = 3
        }
        let layer = HYV4FlashEngramLayer(hiddenSize: 8, engram: cfg, layerZeroBasedIndex: 1)
        let before = layer.hashSpec.computeFlatIndices(tokenIds: [1, 2], layerZeroBasedIndex: 1, padTokenId: 4)
        let table = MLXArray([Int32(1), 1, 2, 4, 3, 2, 0])
        try layer.update(parameters: ModuleParameters.unflattened([("lookup_table", table)]), verify: .noUnusedKeys)
        let after = layer.hashSpec.computeFlatIndices(tokenIds: [1, 2], layerZeroBasedIndex: 1, padTokenId: 4)
        #expect(before != after)
        #expect(after == [7, 19, 38, 45, 10, 11, 40, 56])
        let streams = MLXArray.ones([1, 3, 4, 8])
        let out = layer(tokenIds: MLXArray([Int32(1), 3, 4]), streams: streams)
        #expect(abs(out[0, 1, 0..., 0...] - streams[0, 1, 0..., 0...]).max().item(Float.self) == 0)
        let short = MLXArray([Int32(1), 1, 2])
        #expect(throws: BasaltError.self) {
            _ = try layer.update(parameters: ModuleParameters.unflattened([("lookup_table", short)]), verify: .noUnusedKeys)
        }
    }
}
