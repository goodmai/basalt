import Foundation
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum CorpusTrainingFixture {
    static func stableSample() -> MachVMSnapshot? {
        MachVMSnapshot(swapouts: 0, pageSizeBytes: 16_384, physFootprintBytes: 4_000_000)
    }

    static func train(
        _ engine: MLXInferenceEngine, _ request: CorpusTrainRequest, lease: StepLease? = nil
    ) async throws -> CorpusTrainReport {
        let observed = Mutex(0)
        let report = try await engine.trainCorpus(
            request, transport: URLSessionCorpusTransport(), home: FileManager.default.homeDirectoryForCurrentUser,
            environment: [:], lease: lease
        ) {
            observed.withLock { $0 += 1 }
            return stableSample()
        }
        let samples = observed.withLock { $0 }
        #expect(samples == request.iterations - (report.resumedAt ?? 0) + 1)
        return report
    }
}
