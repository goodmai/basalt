import BasaltCore
import Foundation
import Testing

@Suite("JEPA episode and suite metrics")
struct W55JEPASummaryTests {
    @Test("A decoded count must match the episode steps", arguments: [-1, 1, Int.max])
    func decodedCount(_ count: Int) throws {
        var episode = JEPAEpisodeSummary { $0.episodeID = "bad" }
        episode.stepsExecuted = count
        let decoded = try JSONDecoder().decode(JEPAEpisodeSummary.self, from: JSONEncoder().encode(episode))
        let valid = try JEPAEpisodeEvaluator.summarizeEpisode(trace(reward: 1))
        #expect(throws: BasaltError.self) {
            _ = try JEPAEpisodeEvaluator.aggregateSuite(suiteID: "suite", policyMode: .mpcPlanner, episodes: [valid, decoded])
        }
    }

    @Test("Two finite per-episode returns cannot overflow the suite mean")
    func excessiveReturns() throws {
        let episodes = ["first", "second"].map { id in
            JEPAEpisodeSummary {
                $0.episodeID = id
                $0.totalReturn = .greatestFiniteMagnitude
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try JEPAEpisodeEvaluator.aggregateSuite(suiteID: "suite", policyMode: .mpcPlanner, episodes: episodes)
        }
    }

    private func trace(reward: Double, energy: Double = 1, distance: Double = 1) -> JEPAEpisodeRolloutTrace {
        let steps = (0 ..< 2).map { index in
            JEPAEpisodeStepRecord(
                stepIndex: index, action: [0.0], plannedEnergy: energy, plannerIterations: 1,
                outcome: .init(
                    goalDistanceBefore: 0.5, goalDistanceAfter: distance, reward: reward,
                    isTerminal: false, isSuccess: false))
        }
        return JEPAEpisodeRolloutTrace(
            task: .init(episodeID: "episode", taskName: "goal", seed: 1), policyMode: .mpcPlanner,
            initialGoalDistance: 0.5, steps: steps, terminationReason: .stepBudgetExhausted)
    }

    @Test("A finite rollout must yield finite metrics")
    func derivedValues() {
        let huge = Double.greatestFiniteMagnitude
        for rollout in [trace(reward: huge), trace(reward: 1, energy: huge), trace(reward: 1, distance: huge)] {
            #expect(throws: BasaltError.self) {
                _ = try JEPAEpisodeEvaluator.summarizeEpisode(rollout)
            }
        }
    }

    @Test("A valid suite preserves the step count and signed return through JSON")
    func roundTrip() throws {
        let episode = try JEPAEpisodeEvaluator.summarizeEpisode(trace(reward: -2))
        let suite = try JEPAEpisodeEvaluator.aggregateSuite(suiteID: "suite", policyMode: .mpcPlanner, episodes: [episode])
        let decoded = try JSONDecoder().decode(JEPAHeldOutSuiteReport.self, from: suite.encodedJSON())
        #expect(decoded.totalStepsExecuted == 2)
        #expect(decoded.meanReturn == -4)
        #expect(decoded.episodes == [episode])
    }

    @Test("A finite action with an unrepresentable variance is rejected")
    func overflowingSpread() throws {
        #expect(throws: BasaltError.self) {
            _ = try JEPAEpisodeEvaluator.evaluatePolicyHealth(actions: [[Double.greatestFiniteMagnitude], [0]])
        }
    }
}
