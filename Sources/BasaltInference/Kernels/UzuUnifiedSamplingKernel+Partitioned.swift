import BasaltCore
import MLX

extension UzuUnifiedSamplingKernel {
    public static func samplePartitioned(
        logits: MLXArray,
        config: UzuUnifiedSamplingConfig,
        bias: ValidatedLogitBias? = nil,
        penalties: FusedGPUSamplerPenalties = FusedGPUSamplerPenalties(),
        penaltyHistory: MLXArray? = nil,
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
            penalties: penalties,
            seed: config.requestSeed
        )
        return PartitionedTopKSamplerKernel.sample(
            logits: logits,
            config: partitionedConfig,
            bias: biasArray,
            penaltyHistory: penaltyHistory,
            useMetal: useMetal
        )
    }
}
