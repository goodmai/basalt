import BasaltCore
import Foundation
import MLXLMCommon

extension MLXInferenceEngine {
    public func adjustElasticVRAM(reserveMiB: Int?, freeMemoryBytes: Int64) async throws(BasaltError) -> ElasticVRAMStatus? {
        guard let container = state.attached?.container else { return nil }
        let epoch = modelEpoch
        let status = await container.performEvaluating(nonSendable: ()) { context, _ in
            ExpertStreamingLoader.store(in: context.model)?.adjustElasticVRAM(
                reserveMiB: reserveMiB,
                freeMemoryBytes: freeMemoryBytes
            )
        }
        try checkElasticModel(epoch, container: container)
        return status
    }

    func checkElasticModel(_ epoch: ModelEpoch, container: ModelContainer) throws(BasaltError) {
        guard epoch == modelEpoch, state.attached?.container === container else {
            throw .serverBusy(retryAfterSeconds: nil)
        }
    }
}
