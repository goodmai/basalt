import Foundation
import MLX
import BasaltCore
@testable import BasaltInference

extension TinyModel {
    static let nemotronDecisionConfig: NemotronDecisionConfig = {
        var config = NemotronDecisionConfig(
            hiddenSize: 64,
            hiddenLayers: 2,
            intermediateSize: 128,
            attentionHeads: 4,
            kvHeads: 2,
            vocabSize: 256
        )
        config.headDim = 16
        config.maxPositionEmbeddings = 512
        config.modelMaxLength = 256
        config.ropeParameters = NemotronRopeParameters(originalMaxPositionEmbeddings: 32)
        return config
    }()

    static func makeNemotronDecision(config: NemotronDecisionConfig = nemotronDecisionConfig) throws -> NemotronDecisionModel {
        let model = try withRandomState(MLXRandom.RandomState(seed: 1685)) {
            try NemotronDecisionModel(config)
        }
        eval(model)
        return model
    }
}
