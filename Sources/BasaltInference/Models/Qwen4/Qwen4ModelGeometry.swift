import Foundation

public struct Qwen4ModelGeometry: Sendable, Equatable {
    public let core: CoreDims
    public let ssm: SSMDims
    public let attention: AttentionDims

    public var hiddenSize: Int { core.hiddenSize }
    public var hcCount: Int { core.hcCount }
    public var hcLowrank: Int { core.hcLowrank }
    public var moeIntermediateSize: Int { core.moeIntermediateSize }
    public var numExpertsPerToken: Int { core.numExpertsPerToken }
    public var numExperts: Int { core.numExperts }
    public var numHiddenLayers: Int { ssm.numHiddenLayers }
    public var qsaInterval: Int { ssm.qsaInterval }
    public var ssmStateSize: Int { ssm.ssmStateSize }
    public var ssmKHeads: Int { ssm.ssmKHeads }
    public var ssmVHeads: Int { ssm.ssmVHeads }
    public var numAttentionHeads: Int { attention.numAttentionHeads }
    public var numKeyValueHeads: Int { attention.numKeyValueHeads }
    public var headDim: Int { attention.headDim }
    public var indexerNHeads: Int { attention.indexerNHeads }
    public var indexerHeadDim: Int { attention.indexerHeadDim }
    public var indexerBudget: Int { attention.indexerBudget }

    public static let flashNext = Qwen4ModelGeometry(
        core: CoreDims(
            hiddenSize: 2560,
            hcCount: 4,
            hcLowrank: 256,
            moeIntermediateSize: 640,
            numExpertsPerToken: 10,
            numExperts: 512
        ),
        ssm: SSMDims(
            numHiddenLayers: 48,
            qsaInterval: 4,
            ssmStateSize: 128,
            ssmKHeads: 16,
            ssmVHeads: 48
        ),
        attention: AttentionDims(
            numAttentionHeads: 24,
            numKeyValueHeads: 2,
            headDim: 256,
            indexerNHeads: 4,
            indexerHeadDim: 128,
            indexerBudget: 2048
        )
    )

    public static let qwen4Lite35B = Qwen4ModelGeometry(
        core: CoreDims(
            hiddenSize: 2048,
            hcCount: 4,
            hcLowrank: 320,
            moeIntermediateSize: 512,
            numExpertsPerToken: 8,
            numExperts: 256
        ),
        ssm: SSMDims(
            numHiddenLayers: 40,
            qsaInterval: 4,
            ssmStateSize: 128,
            ssmKHeads: 16,
            ssmVHeads: 32
        ),
        attention: AttentionDims(
            numAttentionHeads: 16,
            numKeyValueHeads: 2,
            headDim: 256,
            indexerNHeads: 16,
            indexerHeadDim: 256,
            indexerBudget: 2048
        )
    )

    public init(core: CoreDims, ssm: SSMDims, attention: AttentionDims) {
        self.core = core
        self.ssm = ssm
        self.attention = attention
    }

    public init(
        configuration: Qwen4Configuration,
        moeIntermediateSize: Int = 512,
        numExpertsPerToken: Int = 8,
        numExperts: Int = 256
    ) {
        let interval = Self.inferQSAInterval(layerTypes: configuration.layerTypes)
        self.core = CoreDims(
            hiddenSize: configuration.hiddenSize,
            hcCount: configuration.hcCount,
            hcLowrank: configuration.hcLowrank,
            moeIntermediateSize: moeIntermediateSize,
            numExpertsPerToken: numExpertsPerToken,
            numExperts: numExperts
        )
        self.ssm = SSMDims(
            numHiddenLayers: configuration.numHiddenLayers,
            qsaInterval: interval,
            ssmStateSize: configuration.linearKeyHeadDim,
            ssmKHeads: configuration.linearNumKeyHeads,
            ssmVHeads: configuration.linearNumValueHeads
        )
        self.attention = AttentionDims(
            numAttentionHeads: configuration.numAttentionHeads,
            numKeyValueHeads: configuration.numKeyValueHeads,
            headDim: configuration.headDim,
            indexerNHeads: configuration.indexerNHeads,
            indexerHeadDim: configuration.indexerHeadDim,
            indexerBudget: configuration.indexerBudget
        )
    }

    public var ssmConvChannels: Int { 2 * ssmStateSize * ssmKHeads + ssmStateSize * ssmVHeads }
    public var ssmValueDim: Int { ssmStateSize * ssmVHeads }
    public var gdnFusedRows: Int { ssmConvChannels + ssmValueDim + 2 * ssmVHeads }
    public var hcDim: Int { hcCount * hiddenSize }
    public var qFullRows: Int { numAttentionHeads * headDim * 2 }
    public var qOutRows: Int { numAttentionHeads * headDim }
    public var kvRows: Int { numKeyValueHeads * headDim }
    public var indexerQRows: Int { indexerNHeads * indexerHeadDim }
    public var selectionBudgetCells: Int { indexerBudget + 3 }
    public var qChunks64: Int { (selectionBudgetCells + 63) / 64 }
    public var qChunks32: Int { (selectionBudgetCells + 31) / 32 }

    private static func inferQSAInterval(layerTypes: [String]) -> Int {
        if let firstIdx = layerTypes.firstIndex(of: "indexed_attention") {
            return firstIdx + 1
        }
        return 4
    }
}

extension Qwen4ModelGeometry {
    public struct CoreDims: Sendable, Equatable {
        public let hiddenSize: Int
        public let hcCount: Int
        public let hcLowrank: Int
        public let moeIntermediateSize: Int
        public let numExpertsPerToken: Int
        public let numExperts: Int

        public init(
            hiddenSize: Int,
            hcCount: Int,
            hcLowrank: Int,
            moeIntermediateSize: Int,
            numExpertsPerToken: Int,
            numExperts: Int
        ) {
            self.hiddenSize = hiddenSize
            self.hcCount = hcCount
            self.hcLowrank = hcLowrank
            self.moeIntermediateSize = moeIntermediateSize
            self.numExpertsPerToken = numExpertsPerToken
            self.numExperts = numExperts
        }
    }

    public struct SSMDims: Sendable, Equatable {
        public let numHiddenLayers: Int
        public let qsaInterval: Int
        public let ssmStateSize: Int
        public let ssmKHeads: Int
        public let ssmVHeads: Int

        public init(
            numHiddenLayers: Int,
            qsaInterval: Int,
            ssmStateSize: Int,
            ssmKHeads: Int,
            ssmVHeads: Int
        ) {
            self.numHiddenLayers = numHiddenLayers
            self.qsaInterval = qsaInterval
            self.ssmStateSize = ssmStateSize
            self.ssmKHeads = ssmKHeads
            self.ssmVHeads = ssmVHeads
        }
    }

    public struct AttentionDims: Sendable, Equatable {
        public let numAttentionHeads: Int
        public let numKeyValueHeads: Int
        public let headDim: Int
        public let indexerNHeads: Int
        public let indexerHeadDim: Int
        public let indexerBudget: Int

        public init(
            numAttentionHeads: Int,
            numKeyValueHeads: Int,
            headDim: Int,
            indexerNHeads: Int,
            indexerHeadDim: Int,
            indexerBudget: Int
        ) {
            self.numAttentionHeads = numAttentionHeads
            self.numKeyValueHeads = numKeyValueHeads
            self.headDim = headDim
            self.indexerNHeads = indexerNHeads
            self.indexerHeadDim = indexerHeadDim
            self.indexerBudget = indexerBudget
        }
    }
}
