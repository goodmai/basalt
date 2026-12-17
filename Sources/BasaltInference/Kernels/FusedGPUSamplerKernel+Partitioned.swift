import BasaltCore
import MLX

extension FusedGPUSamplerKernel {
    public static func samplePartitioned(
        logits: MLXArray,
        config: FusedGPUSamplerConfig,
        bias: ValidatedLogitBias? = nil,
        penaltyTokens: MLXArray? = nil,
        positionCounter: UInt64 = 0,
        useMetal: Bool = true
    ) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let biasArray: MLXArray? = (bias != nil && vocab > 0)
            ? MLXArray(bias!.denseVector(vocabSize: vocab))
            : nil
        let partitionedConfig = PartitionedTopKSamplerConfig(
            topK: config.topK > 0 ? config.topK : 64,
            topP: config.topP,
            minP: config.minP,
            temperature: config.temperature,
            penalties: config.penalties,
            seed: config.seed ?? 0
        ).withPosition(positionCounter)
        return PartitionedTopKSamplerKernel.sample(
            logits: logits,
            config: partitionedConfig,
            bias: biasArray,
            penaltyHistory: penaltyTokens,
            useMetal: useMetal
        )
    }
}
