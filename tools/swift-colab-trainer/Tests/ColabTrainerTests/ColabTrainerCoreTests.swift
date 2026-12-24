import ColabTrainerCore
import Foundation
import Testing

@Suite("Swift Colab Trainer Core and Fault Tolerance")
struct ColabTrainerCoreTests {
    @Test("Config validation enforces SSRF host allowlist, HTTPS rule, flat Codable JSON, and positive bounds")
    func configValidationAndSSRF() throws {
        #expect(throws: ColabTrainerError.self) {
            _ = try HostTransportConfig(endpointURL: "http://evil.example.com/v1/telemetry")
        }
        #expect(throws: ColabTrainerError.self) {
            _ = try HostTransportConfig(endpointURL: "http://127.0.0.1:8787/v1/telemetry", allowInsecureLoopbackHTTP: false)
        }
        let okLoopback = try HostTransportConfig(endpointURL: "http://127.0.0.1:8787/v1/telemetry")
        #expect(okLoopback.allowedHosts.contains("127.0.0.1"))
        let okTLS = try HostTransportConfig(endpointURL: "https://telemetry.example.org/ingest", allowedHosts: ["telemetry.example.org"])
        #expect(okTLS.endpointURL == "https://telemetry.example.org/ingest")
        #expect(throws: (any Error).self) {
            let bad = Data(#"{"runID":"bad id with spaces","mode":"train","totalSteps":5}"#.utf8)
            _ = try JSONDecoder().decode(TrainerConfig.self, from: bad)
        }
        #expect(throws: (any Error).self) {
            let bad = Data(#"{"runID":"ok","mode":"train","totalSteps":0}"#.utf8)
            _ = try JSONDecoder().decode(TrainerConfig.self, from: bad)
        }
        #expect(throws: (any Error).self) {
            let bad = Data(#"{"runID":"ok","mode":"train","totalSteps":5,"adapters":{"compute":"cuda-subprocess"}}"#.utf8)
            _ = try JSONDecoder().decode(TrainerConfig.self, from: bad)
        }
        let validJSON = Data(#"{"runID":"flat-ok","mode":"bench","totalSteps":5,"dryRun":true}"#.utf8)
        let decoded = try JSONDecoder().decode(TrainerConfig.self, from: validJSON)
        #expect(decoded.runID == "flat-ok" && decoded.mode == .bench && decoded.dryRun)
    }

    @Test("RetryPolicy validates decoded JSON bounds, avoids overflow, and stays deterministic per seed")
    func retryPolicyDeterminismAndDecode() throws {
        let policy = try RetryPolicy(maxAttempts: 10, baseDelayMs: 100, maxDelayMs: 5_000, jitterFraction: 0.2)
        let d1 = policy.delayMilliseconds(attempt: 10, seed: 99)
        let d2 = policy.delayMilliseconds(attempt: 10, seed: 99)
        #expect(d1 == d2 && d1 >= 1 && d1 <= 5_000)
        #expect(policy.delayMilliseconds(attempt: 1_000, seed: 42) <= 5_000)
        #expect(throws: (any Error).self) {
            let bad = Data(#"{"maxAttempts":4,"baseDelayMs":18446744073709551615,"maxDelayMs":18446744073709551615,"jitterFraction":10.0}"#.utf8)
            _ = try JSONDecoder().decode(RetryPolicy.self, from: bad)
        }
        #expect(throws: (any Error).self) {
            let bad = Data(#"{"maxAttempts":0,"baseDelayMs":10,"maxDelayMs":100,"jitterFraction":0.1}"#.utf8)
            _ = try JSONDecoder().decode(RetryPolicy.self, from: bad)
        }
    }

    @Test("CircuitBreakerState transitions closed to open to halfOpen to closed")
    func circuitBreakerTransitions() throws {
        var breaker = try CircuitBreakerState(failureThreshold: 2, cooldownSeconds: 10.0)
        let firstAllow = breaker.allowRequest(nowSeconds: 0.0)
        #expect(firstAllow)
        breaker.recordFailure(nowSeconds: 1.0)
        #expect(breaker.phase == .closed)
        breaker.recordFailure(nowSeconds: 2.0)
        #expect(breaker.phase == .open)
        let blocked = breaker.allowRequest(nowSeconds: 5.0)
        #expect(!blocked)
        let halfOpenAllow = breaker.allowRequest(nowSeconds: 12.0)
        #expect(halfOpenAllow && breaker.phase == .halfOpen)
        breaker.recordSuccess()
        #expect(breaker.phase == .closed && breaker.consecutiveFailures == 0)
    }

    @Test("NumericalWatchdog handles NaN, loss spikes, deadline reserve, and fatal escalation")
    func watchdogVerdicts() throws {
        let thresholds = try WatchdogThresholds(maxLossSpikeRatio: 3.0, maxGradNorm: 10.0, maxTemperatureC: 85.0, minFreeDiskGB: 5.0, maxConsecutiveFailures: 2, deadlineReserveSeconds: 60.0)
        var watchdog = NumericalWatchdog(thresholds: thresholds)
        let v1 = watchdog.evaluate(loss: 1.0, gradNorm: 1.0, resources: ResourceSnapshot(gpu: GPUResourceMetrics(tempC: 60.0), freeDiskGB: 50.0), remainingDeadlineSeconds: 600.0)
        let v2 = watchdog.evaluate(loss: .nan, gradNorm: 1.0, resources: nil, remainingDeadlineSeconds: 600.0)
        let v3 = watchdog.evaluate(loss: 5.0, gradNorm: 1.0, resources: nil, remainingDeadlineSeconds: 600.0)
        let v4 = watchdog.evaluate(loss: 0.8, gradNorm: 1.0, resources: nil, remainingDeadlineSeconds: 30.0)
        let v5 = watchdog.evaluate(loss: 0.8, gradNorm: 1.0, resources: ResourceSnapshot(gpu: GPUResourceMetrics(tempC: 90.0), freeDiskGB: 50.0), remainingDeadlineSeconds: 600.0)
        #expect(v1.action == .continueRun)
        #expect(v2.action == .reduceLRAndRollback)
        #expect(v3.action == .abortFatal)
        #expect(v4.action == .checkpointAndPause)
        #expect(v5.action == .checkpointAndPause)
    }

    @Test("ChampionGuard rejects regressions and promotes improvements")
    func championGuardPromotion() throws {
        var guardState = try ChampionGuard(minImprovement: 0.05)
        let p1 = guardState.shouldPromote(loss: 2.0, step: 10, path: "s10.bin")
        let p2 = guardState.shouldPromote(loss: 1.98, step: 20, path: "s20.bin")
        let p3 = guardState.shouldPromote(loss: .nan, step: 25, path: "s25.bin")
        let p4 = guardState.shouldPromote(loss: 1.90, step: 30, path: "s30.bin")
        #expect(p1 && !p2 && !p3 && p4 && guardState.championStep == 30)
    }
}
