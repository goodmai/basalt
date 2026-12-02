import Foundation

public enum PhaseOneSchedule {
    public static func progress(step: Int, totalSteps: Int) -> Double {
        min(1, max(0, Double(step) / Double(max(1, totalSteps))))
    }

    public static func targetMomentum(step: Int, totalSteps: Int, start: Double = 0.99, end: Double = 0.999) -> Double {
        end - (end - start) * 0.5 * (1 + cos(Double.pi * progress(step: step, totalSteps: totalSteps)))
    }

    public static func rolloutHorizon(step: Int, totalSteps: Int, full: Int = 8) -> Int {
        let limit = max(1, full)
        let stage = progress(step: step, totalSteps: totalSteps)
        if stage < 1.0 / 3 { return 1 }
        return stage < 2.0 / 3 ? max(1, limit / 2) : limit
    }

    public static func batchHorizon(full: Int = 8) -> Int {
        max(SolverModelConfig.horizons.upperBound, full)
    }

    public static func rolloutWeights(horizon: Int, discount: Double) -> [Double] {
        guard horizon > 0, discount.isFinite, discount >= 0 else { return [] }
        var weights = [1.0]
        for _ in 1 ..< horizon { weights.append((weights.last ?? 1) * discount) }
        let total = weights.reduce(0, +)
        guard total.isFinite, total > 0 else { return [] }
        return weights.map { $0 / total }
    }
}
