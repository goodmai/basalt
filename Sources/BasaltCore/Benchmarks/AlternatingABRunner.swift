import Foundation

public struct ABArmMetrics: Sendable, Equatable, Codable {
    public var tps: Double
    public var ttftMs: Double
    public var bytesHidden: Int64
    public var bytesExposed: Int64
    public var carryoverWasted: Int64
    public var thermalLevel: ThermalLevel

    public init(
        tps: Double,
        ttftMs: Double,
        bytesHidden: Int64 = 0,
        bytesExposed: Int64 = 0,
        carryoverWasted: Int64 = 0,
        thermalLevel: ThermalLevel = .nominal
    ) {
        self.tps = tps
        self.ttftMs = ttftMs
        self.bytesHidden = bytesHidden
        self.bytesExposed = bytesExposed
        self.carryoverWasted = carryoverWasted
        self.thermalLevel = thermalLevel
    }

    enum CodingKeys: String, CodingKey {
        case tps
        case ttftMs = "ttft_ms"
        case bytesHidden = "bytes_hidden"
        case bytesExposed = "bytes_exposed"
        case carryoverWasted = "carryover_wasted"
        case thermalLevel = "thermal_level"
    }
}

public struct ABThermalGateConfig: Sendable, Equatable, Codable {
    public var maxThermalLevel: ThermalLevel
    public var maxCooldownRetries: Int
    public var cooldownDelay: Duration

    public init(
        maxThermalLevel: ThermalLevel = .fair,
        maxCooldownRetries: Int = 5,
        cooldownDelay: Duration = .seconds(5)
    ) {
        self.maxThermalLevel = maxThermalLevel
        self.maxCooldownRetries = max(0, maxCooldownRetries)
        self.cooldownDelay = cooldownDelay
    }

    enum CodingKeys: String, CodingKey {
        case maxThermalLevel = "max_thermal_level"
        case maxCooldownRetries = "max_cooldown_retries"
        case cooldownDelay = "cooldown_delay"
    }
}

public struct AlternatingABConfig: Sendable, Equatable, Codable {
    public var rounds: Int
    public var flipOrderPerRound: Bool
    public var thermalGate: ABThermalGateConfig
    public var baselineLabel: String
    public var candidateLabel: String
    public var rigDigest: String

    public init(
        rounds: Int = 4,
        flipOrderPerRound: Bool = true,
        thermalGate: ABThermalGateConfig = ABThermalGateConfig(),
        baselineLabel: String = "baseline",
        candidateLabel: String = "candidate",
        rigDigest: String = "HEAD"
    ) {
        self.rounds = max(1, rounds)
        self.flipOrderPerRound = flipOrderPerRound
        self.thermalGate = thermalGate
        self.baselineLabel = baselineLabel
        self.candidateLabel = candidateLabel
        self.rigDigest = rigDigest
    }

    enum CodingKeys: String, CodingKey {
        case rounds
        case flipOrderPerRound = "flip_order_per_round"
        case thermalGate = "thermal_gate"
        case baselineLabel = "baseline_label"
        case candidateLabel = "candidate_label"
        case rigDigest = "rig_digest"
    }
}

public struct AlternatingABRound: Sendable, Equatable, Codable {
    public var roundIndex: Int
    public var order: String
    public var baseline: ABArmMetrics
    public var candidate: ABArmMetrics
    public var tpsDelta: Double
    public var ttftDeltaMs: Double
    public var bytesHiddenDelta: Int64
    public var bytesExposedDelta: Int64
    public var carryoverWastedDelta: Int64

    public init(roundIndex: Int, order: String, baseline: ABArmMetrics, candidate: ABArmMetrics) {
        self.roundIndex = roundIndex
        self.order = order
        self.baseline = baseline
        self.candidate = candidate
        self.tpsDelta = candidate.tps - baseline.tps
        self.ttftDeltaMs = candidate.ttftMs - baseline.ttftMs
        self.bytesHiddenDelta = candidate.bytesHidden - baseline.bytesHidden
        self.bytesExposedDelta = candidate.bytesExposed - baseline.bytesExposed
        self.carryoverWastedDelta = candidate.carryoverWasted - baseline.carryoverWasted
    }

    enum CodingKeys: String, CodingKey {
        case roundIndex = "round_index"
        case order, baseline, candidate
        case tpsDelta = "tps_delta"
        case ttftDeltaMs = "ttft_delta_ms"
        case bytesHiddenDelta = "bytes_hidden_delta"
        case bytesExposedDelta = "bytes_exposed_delta"
        case carryoverWastedDelta = "carryover_wasted_delta"
    }
}

public struct AlternatingABReport: Sendable, Equatable, Codable {
    public var config: AlternatingABConfig
    public var rounds: [AlternatingABRound]
    public var meanTPSDelta: Double
    public var meanTPSSpeedup: Double
    public var meanTTFTDeltaMs: Double
    public var totalBytesHiddenDelta: Int64
    public var totalBytesExposedDelta: Int64
    public var totalCarryoverWastedDelta: Int64
    public var tpsPValue: Double

    public init(config: AlternatingABConfig, rounds: [AlternatingABRound]) {
        self.config = config
        self.rounds = rounds
        let count = Double(max(1, rounds.count))
        self.meanTPSDelta = rounds.reduce(0.0) { $0 + $1.tpsDelta } / count
        let meanBaseTPS = rounds.reduce(0.0) { $0 + $1.baseline.tps } / count
        let meanCandTPS = rounds.reduce(0.0) { $0 + $1.candidate.tps } / count
        self.meanTPSSpeedup = meanBaseTPS > 0 ? meanCandTPS / meanBaseTPS : 1.0
        self.meanTTFTDeltaMs = rounds.reduce(0.0) { $0 + $1.ttftDeltaMs } / count
        self.totalBytesHiddenDelta = rounds.reduce(0) { $0 + $1.bytesHiddenDelta }
        self.totalBytesExposedDelta = rounds.reduce(0) { $0 + $1.bytesExposedDelta }
        self.totalCarryoverWastedDelta = rounds.reduce(0) { $0 + $1.carryoverWastedDelta }
        self.tpsPValue = PairedTestStatistics.signFlipPermutationPValue(pairedDeltas: rounds.map(\.tpsDelta))
    }

    enum CodingKeys: String, CodingKey {
        case config, rounds
        case meanTPSDelta = "mean_tps_delta"
        case meanTPSSpeedup = "mean_tps_speedup"
        case meanTTFTDeltaMs = "mean_ttft_delta_ms"
        case totalBytesHiddenDelta = "total_bytes_hidden_delta"
        case totalBytesExposedDelta = "total_bytes_exposed_delta"
        case totalCarryoverWastedDelta = "total_carryover_wasted_delta"
        case tpsPValue = "tps_p_value"
    }
}

public struct AlternatingABRunner: Sendable {
    private let thermalLevel: @Sendable () -> ThermalLevel
    private let sleep: @Sendable (Duration) async throws -> Void

    public init(
        thermalLevel: @escaping @Sendable () -> ThermalLevel = ThermalLevel.current,
        sleep: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }
    ) {
        self.thermalLevel = thermalLevel
        self.sleep = sleep
    }

    public func run(
        config: AlternatingABConfig,
        runBaseline: @Sendable (Int) async throws -> ABArmMetrics,
        runCandidate: @Sendable (Int) async throws -> ABArmMetrics
    ) async throws(BasaltError) -> AlternatingABReport {
        var rounds: [AlternatingABRound] = []
        rounds.reserveCapacity(config.rounds)
        for index in 0 ..< config.rounds {
            try checkCancellation()
            let candidateFirst = config.flipOrderPerRound && !index.isMultiple(of: 2)
            let pair = try await executeRound(
                index: index,
                candidateFirst: candidateFirst,
                config: config,
                runBaseline: runBaseline,
                runCandidate: runCandidate
            )
            rounds.append(AlternatingABRound(
                roundIndex: index,
                order: candidateFirst ? "B-A" : "A-B",
                baseline: pair.baseline,
                candidate: pair.candidate
            ))
        }
        return AlternatingABReport(config: config, rounds: rounds)
    }

    private func executeRound(
        index: Int,
        candidateFirst: Bool,
        config: AlternatingABConfig,
        runBaseline: @Sendable (Int) async throws -> ABArmMetrics,
        runCandidate: @Sendable (Int) async throws -> ABArmMetrics
    ) async throws(BasaltError) -> (baseline: ABArmMetrics, candidate: ABArmMetrics) {
        if candidateFirst {
            let candidate = try await runGuardedArm(index: index, config: config, body: runCandidate)
            let baseline = try await runGuardedArm(index: index, config: config, body: runBaseline)
            return (baseline, candidate)
        }
        let baseline = try await runGuardedArm(index: index, config: config, body: runBaseline)
        let candidate = try await runGuardedArm(index: index, config: config, body: runCandidate)
        return (baseline, candidate)
    }

    private func runGuardedArm(
        index: Int,
        config: AlternatingABConfig,
        body: @Sendable (Int) async throws -> ABArmMetrics
    ) async throws(BasaltError) -> ABArmMetrics {
        let thermal = try await waitForThermalGate(config: config)
        var metrics: ABArmMetrics
        do {
            metrics = try await body(index)
        } catch let error as BasaltError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("A/B arm failed at round \(index): \(error.localizedDescription)")
        }
        if Self.severity(metrics.thermalLevel) < Self.severity(thermal) {
            metrics.thermalLevel = thermal
        }
        return metrics
    }

    private func waitForThermalGate(config: AlternatingABConfig) async throws(BasaltError) -> ThermalLevel {
        var attempts = 0
        while true {
            try checkCancellation()
            let current = thermalLevel()
            if Self.severity(current) <= Self.severity(config.thermalGate.maxThermalLevel) {
                return current
            }
            guard attempts < config.thermalGate.maxCooldownRetries else {
                throw .serverBusy(retryAfterSeconds: ThermalDirective.retryAfterSeconds)
            }
            attempts += 1
            do {
                try await sleep(config.thermalGate.cooldownDelay)
            } catch is CancellationError {
                throw .cancelled
            } catch {
                throw .inferenceError("A/B thermal cooldown interrupted: \(error.localizedDescription)")
            }
        }
    }

    private func checkCancellation() throws(BasaltError) {
        if Task.isCancelled {
            throw .cancelled
        }
    }

    public static func severity(_ level: ThermalLevel) -> Int {
        switch level {
        case .nominal: 0
        case .fair: 1
        case .serious: 2
        case .critical: 3
        }
    }
}
