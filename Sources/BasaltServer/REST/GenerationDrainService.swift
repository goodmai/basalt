import Foundation
import ServiceLifecycle
import BasaltCore

struct GenerationDrainService: Service {
    let orchestrator: any ModelOrchestrating
    let deadline: Duration
    var studio: StudioJobRegistry? = nil

    func run() async throws {
        try? await gracefulShutdown()
        await drain()
    }

    func drain() async {
        await withTaskCancellationShield {
            async let generation: Void = orchestrator.shutdown(deadline: deadline)
            await studio?.shutdown()
            await generation
        }
    }
}
