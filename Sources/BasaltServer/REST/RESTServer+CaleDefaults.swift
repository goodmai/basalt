import BasaltCore
import Foundation

extension RESTServer {
    static func defaultMicroJevControl(
        orchestrator: any ModelOrchestrating
    ) -> MicroJevGuardrailControl {
        MicroJevGuardrailControl { validated throws(BasaltError) in
            guard await orchestrator.supportsResearchTools, await orchestrator.isLoaded else {
                throw .modelNotLoaded
            }
            let liveRequest = MicroJevLiveScoreRequest(
                input: validated.input,
                profile: validated.profile,
                calibration: validated.calibration,
                threshold: validated.threshold,
                latencyBudgetMs: validated.latencyBudgetMs
            )
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).scoreMicroJev(liveRequest)
            }
            return MicroJevGuardrailResponse(
                decision: report.decision,
                latencyBudgetMs: report.latencyBudgetMs,
                withinLatencyBudget: report.withinLatencyBudget,
                runtimeError: report.runtimeError
            )
        }
    }
}
