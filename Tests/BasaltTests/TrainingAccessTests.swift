import Foundation
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Training and quality stay on the admitted base and adapter revision", .serialized, TrainingScratch())
struct TrainingAccessTests {
    private static let rubric = RubricDefinition(
        name: "short", passThreshold: 0.5,
        criteria: [RubricCriterion(id: "length", weight: 1, spec: .lengthRange(minChars: 1, maxChars: 1000))])

    @Test("An enabled serving adapter admits a rubric but refuses direct training before creating output")
    func activeModel() async throws {
        let (engine, _, _) = try await AdapterServingTests.served()
        let output = try TrainingScratch.make().appending(path: "blocked")
        try await engine.useAdapter("a")
        let row = QualitySuiteMetricsTests.row("active")
        let report = try await engine.evaluateRubric(Self.rubric, rows: [row], maxTokens: 2)
        #expect(report.prompts == 1)
        let failure = await #expect(throws: BasaltError.self) {
            _ = try await engine.train(LabTrainTests.request(output: output))
        }
        #expect(failure?.localizedDescription.contains("adapter") == true)
        #expect(!FileManager.default.fileExists(atPath: output.path))
        #expect(await engine.activeAdapter == "a")
        await engine.markAdapterSwitchInFlight()
        await #expect(throws: BasaltError.self) {
            _ = try await engine.evaluateRubric(Self.rubric, rows: [row], maxTokens: 1)
        }
    }

    @Test("Changing adapters and returning to base invalidates a prepared corpus and quality result")
    func revision() async throws {
        let (engine, _, _) = try await AdapterServingTests.served()
        let stamp = try await engine.trainingBase()
        try await engine.useAdapter("a")
        try await engine.useAdapter(nil)
        await #expect(throws: BasaltError.self) { try await engine.validateWeights(stamp) }
        await #expect(throws: BasaltError.self) { try await engine.validateTrainingBase(stamp) }
        let fresh = try await engine.trainingBase()
        #expect(fresh.epoch == stamp.epoch && fresh.revision != stamp.revision)
        let answer = try await engine.trainingRun(fresh) { _ in 12 }
        #expect(answer == 12)
        #expect(await !engine.modelFacts.switchingAdapter)
        try await engine.useAdapter("b")
    }

    @Test("A queued training body must recheck its base before any local writes", arguments: [false, true])
    func queued(_ replace: Bool) async throws {
        let (engine, _, _) = try await AdapterServingTests.served()
        let stamp = try await engine.trainingBase()
        let fresh = try TinyModel.container(.qwen3)
        let pending = await stamp.container.perform { _ in
            let change = Task {
                try await engine.trainingRun(stamp) { _ in
                    Issue.record("A stale training body ran")
                    return 0
                }
            }
            let started = await AdapterServingTests.until { await engine.modelFacts.switchingAdapter }
            #expect(started)
            if started {
                await #expect(throws: BasaltError.self) { try await engine.useAdapter(nil) }
                await #expect(throws: BasaltError.self) { try await engine.loadAdapters([:]) }
            }
            if replace {
                await engine.attach(fresh, fingerprint: "replacement")
                await engine.markAdapterSwitchInFlight()
            } else {
                change.cancel()
            }
            return change
        }
        await #expect(throws: BasaltError.self) { _ = try await pending.value }
        #expect(await engine.modelFacts.switchingAdapter == replace)
        if replace {
            #expect(await engine.modelFingerprint == "replacement")
        } else {
            try await engine.useAdapter("b")
        }
    }

    @Test("A pending apply or restore blocks both the beginning and the end of a read", arguments: [false, true])
    func pendingDelta(_ restoring: Bool) async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let stamp = try await engine.weightStamp()
        await engine.putPendingDelta(restoring: restoring)
        await #expect(throws: BasaltError.self) { _ = try await engine.weightStamp() }
        await #expect(throws: BasaltError.self) { try await engine.validateWeights(stamp) }
    }

    @Test("A step may not proceed from an old base after a complete adapter cycle")
    func staleStep() async throws {
        let (engine, _, _) = try await AdapterServingTests.served()
        let steps = try await engine.adapterSteps(layers: nil, rank: 2, lease: nil, what: "check")
        try await engine.useAdapter("a")
        try await engine.useAdapter(nil)
        await #expect(throws: BasaltError.self) { try await steps.confirm() }
        let fresh = try await engine.adapterSteps(layers: nil, rank: 2, lease: nil, what: "check")
        var state = AdapterState(optimizer: TrainingOptimizerFactory.make(.adamw, learningRate: 1e-3))
        let answer = try await fresh.section(&state) { _, _ in 12 }
        #expect(answer == 12)
        #expect(await !engine.modelFacts.switchingAdapter)
    }

    @Test("A queued adapter step refuses serving switches, release and cancellation do not detach a live adapter")
    func stepReservation() async throws {
        let (engine, _, _) = try await AdapterServingTests.served()
        let steps = try await engine.adapterSteps(layers: nil, rank: 2, lease: nil, what: "check")
        let pending = await steps.container.perform { _ in
            let change = Task {
                var state = AdapterState(optimizer: TrainingOptimizerFactory.make(.adamw, learningRate: 1e-3))
                return try await steps.section(&state) { _, _ in
                    Issue.record("A cancelled adapter step executed")
                    return 0
                }
            }
            let started = await AdapterServingTests.until { await engine.modelFacts.switchingAdapter }
            #expect(started)
            if started { await #expect(throws: BasaltError.self) { try await engine.useAdapter("a") } }
            change.cancel()
            return change
        }
        await #expect(throws: BasaltError.self) { _ = try await pending.value }
        #expect(await !engine.modelFacts.switchingAdapter)
        try await engine.useAdapter("a")
        #expect(await engine.activeAdapter == "a")
    }

    @Test("A failed training body relinquishes the reservation")
    func failure() async throws {
        let (engine, _, _) = try await AdapterServingTests.served()
        let stamp = try await engine.trainingBase()
        await #expect(throws: BasaltError.self) {
            _ = try await engine.trainingRun(stamp) { _ -> Int in throw BasaltError.invalidRequestStructure(details: "fixture") }
        }
        #expect(await !engine.modelFacts.switchingAdapter)
        try await engine.useAdapter("a")
    }
}

extension MLXInferenceEngine {
    fileprivate func putPendingDelta(restoring: Bool) {
        record(.learned(modelEpoch) {
            $0.deltas["pending"] = AppliedDelta(restoring: restoring ? OverlayID(rawValue: 1) : nil)
        })
    }
}
