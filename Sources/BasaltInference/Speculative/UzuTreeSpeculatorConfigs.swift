import Foundation

public struct UzuConfidenceHeadConfig: Codable, Sendable, Equatable {
    public let modelDim: Int
    public let poolHiddenDim: Int
    public let edgeHiddenDim: Int
    public let candidates: Int
    public let children: Int
    public let vocabSize: Int
    public let logitCap: Float
    public let epsilon: Float

    enum CodingKeys: String, CodingKey {
        case modelDim = "model_dim"
        case poolHiddenDim = "pool_hidden_dim"
        case edgeHiddenDim = "edge_hidden_dim"
        case candidates
        case children
        case vocabSize = "vocab_size"
        case logitCap = "logit_cap"
        case epsilon
    }

    public init(
        modelDim: Int = 64,
        poolHiddenDim: Int = 16,
        edgeHiddenDim: Int = 128,
        candidates: Int = 32,
        children: Int = 4,
        vocabSize: Int = 256
    ) {
        self.modelDim = modelDim
        self.poolHiddenDim = poolHiddenDim
        self.edgeHiddenDim = edgeHiddenDim
        self.candidates = candidates
        self.children = children
        self.vocabSize = vocabSize
        self.logitCap = 20.0
        self.epsilon = 1e-5
    }
}

public struct UzuWeaverConfig: Codable, Sendable, Equatable {
    public let modelDim: Int
    public let targetModelDim: Int
    public let targetEmbeddingDim: Int
    public let numLayers: Int
    public let numHeads: Int
    public let hiddenDim: Int
    public let maxDepth: Int
    public let candidatePoolSize: Int

    enum CodingKeys: String, CodingKey {
        case modelDim = "model_dim"
        case targetModelDim = "target_model_dim"
        case targetEmbeddingDim = "target_embedding_dim"
        case numLayers = "num_layers"
        case numHeads = "num_heads"
        case hiddenDim = "hidden_dim"
        case maxDepth = "max_depth"
        case candidatePoolSize = "candidate_pool_size"
    }

    public init(
        modelDim: Int,
        targetModelDim: Int,
        targetEmbeddingDim: Int,
        numLayers: Int = 2,
        numHeads: Int = 4,
        candidatePoolSize: Int = 32
    ) {
        self.modelDim = modelDim
        self.targetModelDim = targetModelDim
        self.targetEmbeddingDim = targetEmbeddingDim
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.hiddenDim = modelDim * 2
        self.maxDepth = 4
        self.candidatePoolSize = candidatePoolSize
    }
}

public struct UzuDFlareDraftConfig: Codable, Sendable, Equatable {
    public let modelDim: Int
    public let hiddenDim: Int
    public let blockSize: Int
    public let targetLayerIDs: [Int]
    public let numTargetLayers: Int
    public let vocabSize: Int
    public let rmsNormEps: Float

    enum CodingKeys: String, CodingKey {
        case modelDim = "model_dim"
        case hiddenDim = "hidden_dim"
        case blockSize = "block_size"
        case targetLayerIDs = "target_layer_ids"
        case numTargetLayers = "num_target_layers"
        case vocabSize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
    }

    public init(
        modelDim: Int,
        hiddenDim: Int,
        blockSize: Int,
        targetLayerIDs: [Int],
        vocabSize: Int,
        rmsNormEps: Float = 1e-5
    ) {
        self.modelDim = modelDim
        self.hiddenDim = hiddenDim
        self.blockSize = max(1, blockSize)
        self.targetLayerIDs = targetLayerIDs
        self.numTargetLayers = targetLayerIDs.count
        self.vocabSize = vocabSize
        self.rmsNormEps = rmsNormEps
    }
}

public enum UzuMarkovHeadType: String, Codable, Sendable, Equatable {
    case rnnHidden = "rnn_hidden"
}

public struct UzuDSparkConfig: Codable, Sendable, Equatable {
    public let modelDim: Int
    public let vocabSize: Int
    public let numContextTaps: Int
    public let markovRank: Int
    public let markovHeadType: UzuMarkovHeadType
    public let logitSoftCap: Float?
    public let rmsNormEps: Float

    enum CodingKeys: String, CodingKey {
        case modelDim = "model_dim"
        case vocabSize = "vocab_size"
        case numContextTaps = "num_context_taps"
        case markovRank = "markov_rank"
        case markovHeadType = "markov_head_type"
        case logitSoftCap = "logit_soft_cap"
        case rmsNormEps = "rms_norm_eps"
    }

    public init(
        modelDim: Int,
        vocabSize: Int,
        numContextTaps: Int,
        markovRank: Int,
        markovHeadType: UzuMarkovHeadType = .rnnHidden,
        logitSoftCap: Float? = nil
    ) {
        self.modelDim = modelDim
        self.vocabSize = vocabSize
        self.numContextTaps = max(1, numContextTaps)
        self.markovRank = max(1, markovRank)
        self.markovHeadType = markovHeadType
        self.logitSoftCap = logitSoftCap
        self.rmsNormEps = 1e-5
    }
}
