import BasaltCore
import func MLX.withError
import MLXLMCommon

struct EngineWeightStamp: Sendable {
    let container: ModelContainer
    let epoch: ModelEpoch
    let revision: UInt64
    let adapter: String?
    let fingerprint: String?
}

extension MLXInferenceEngine {
    private var changingDeltas: Bool {
        modelFacts.deltas.values.contains { $0.info == nil || $0.restoring != nil }
    }

    func weightStamp() throws(BasaltError) -> EngineWeightStamp {
        guard let container else { throw .modelNotLoaded }
        try checkAdapterIdle()
        guard !changingDeltas else { throw .inferenceError("a weights delta is being applied or restored") }
        guard !Task.isCancelled else { throw .cancelled }
        return EngineWeightStamp(
            container: container, epoch: modelEpoch, revision: modelFacts.weightRevision,
            adapter: activeAdapter, fingerprint: modelFingerprint)
    }

    func validateWeights(_ stamp: EngineWeightStamp) throws(BasaltError) {
        guard !Task.isCancelled else { throw .cancelled }
        guard container === stamp.container, modelEpoch == stamp.epoch else {
            throw .inferenceError("the model was switched during the operation")
        }
        guard modelFacts.weightRevision == stamp.revision, activeAdapter == stamp.adapter,
              !modelFacts.switchingAdapter, !changingDeltas else {
            if modelModified { throw .inferenceError("an overlay or weights delta modified the model during the operation") }
            throw .inferenceError("the loaded model or adapter changed during the operation")
        }
    }

    func trainingBase() throws(BasaltError) -> EngineWeightStamp {
        let stamp = try weightStamp()
        try validateTrainingBase(stamp)
        return stamp
    }

    func validateTrainingBase(_ stamp: EngineWeightStamp) throws(BasaltError) {
        try validateWeights(stamp)
        try checkAdapter(nil)
        guard !modelModified else {
            throw .invalidRequestStructure(details: "an overlay or weights delta changes the live model; undo it before training on the base weights")
        }
    }

    func beginTrainingSlot(_ stamp: EngineWeightStamp) throws(BasaltError) {
        try validateTrainingBase(stamp)
        record(.learned(stamp.epoch) { $0.switchingAdapter = true })
    }

    func endTrainingSlot(_ stamp: EngineWeightStamp) {
        record(.learned(stamp.epoch) { $0.switchingAdapter = false })
    }

    func checkTrainingSlot(_ stamp: EngineWeightStamp) throws(BasaltError) {
        guard !Task.isCancelled else { throw .cancelled }
        guard container === stamp.container, modelEpoch == stamp.epoch, modelFacts.weightRevision == stamp.revision,
              modelFacts.switchingAdapter, activeAdapter == nil, !modelModified else {
            throw .inferenceError("the model changed while waiting for the training slot")
        }
    }

    func trainingRun<Result: Sendable>(
        _ stamp: EngineWeightStamp, _ what: String = "training", _ body: @Sendable (ModelContext) throws -> Result
    ) async throws(BasaltError) -> Result {
        try beginTrainingSlot(stamp)
        defer { endTrainingSlot(stamp) }
        do {
            let result = try await stamp.container.perform { context in
                try await self.checkTrainingSlot(stamp)
                return try context.model.evaluating {
                    try withBasaltForwardProbe(context.probe) { try withError { try body(context) } }
                }
            }
            try checkTrainingSlot(stamp)
            return result
        } catch {
            throw Self.labFailure(error, what)
        }
    }
}
