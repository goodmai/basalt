import BasaltCore
import Foundation
import MLX

extension MLXInferenceEngine {
    public func adjustElasticVRAM(reserveMiB: Int?, freeMemoryBytes: Int64) async throws(BasaltError) -> ElasticVRAMStatus? {
        guard let container = state.attached?.container else { return nil }
        return await container.perform { context in
            ExpertStreamingLoader.store(in: context.model)?.adjustElasticVRAM(
                reserveMiB: reserveMiB,
                freeMemoryBytes: freeMemoryBytes
            )
        }
    }
}
