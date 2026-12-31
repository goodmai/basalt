import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite
struct Dory2DimensionTests {
    @Test
    func rejectsUnrepresentableMLXGeometry() throws {
        let config = try Dory2Configuration.decodeFlexible(from: Data(TinyModel.Family.dory2Config.utf8))
        let limit = Int(Int32.max)
        let mutations: [(inout Dory2Configuration) -> Void] = [
            { $0.hiddenSize = limit + 1 },
            { $0.vocabSize = limit + 1 },
            { $0.intermediateSize = limit + 1 },
            { $0.loopAdapterRank = limit + 1 },
            { $0.loopConditioningHiddenSize = (limit + 1) / 2 },
            { $0.headDim = (limit + 1) / 4 },
            { $0.linearConvKernelDim = limit },
            { $0.maxPositionEmbeddings = limit / 3 + 1 },
            { $0.linearKeyHeadDim = limit / 8 },
            { $0.linearValueHeadDim = (limit + 1) / 4 },
        ]
        for mutate in mutations {
            var invalid = config
            mutate(&invalid)
            #expect(throws: BasaltError.self) {
                _ = try invalid.validated()
            }
        }
        var boundary = config
        boundary.maxPositionEmbeddings = limit / 3
        _ = try boundary.validated()
    }

    @Test
    func enforcesLoopBudgetBeforeCacheOrForward() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try #require(try TinyModel.make(.dory2) as? Dory2Model)
            let config = model.configuration
            let last = (Dory2Configuration.maxVirtualLayers - config.nInputLayers - config.nOutputLayers) / config.nRecurrentLayers
            let tokens = MLXArray([Int32(1)])
            for count in [-1, 0, last + 1, Int.max] {
                #expect(throws: BasaltError.self) {
                    _ = try config.cachePlan(numLoops: count)
                }
                #expect(throws: BasaltError.self) {
                    _ = try model.newCache(parameters: nil, numLoops: count)
                }
                #expect(throws: BasaltError.self) {
                    _ = try model.forward(tokens, cache: nil, numLoops: count)
                }
            }
            var invalid = config
            invalid.layerTypes.removeLast()
            #expect(throws: BasaltError.self) {
                _ = try Dory2CachePlan(config: invalid)
            }
            #expect(try config.cachePlan(numLoops: 2) == model.cachePlan)
        }
    }
}
