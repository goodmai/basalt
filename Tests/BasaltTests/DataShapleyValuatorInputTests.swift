import BasaltCore
import Testing
@testable import BasaltInference

@Suite("Teacher batches and implicit splits in data valuation")
struct DataShapleyValuatorInputTests {
    @Test("Reject invalid fractions before deriving the held-out count", arguments: [
        Double.nan, Double.infinity, Double.greatestFiniteMagnitude,
    ])
    func invalidSplit(fraction: Double) throws {
        let model = try TinyModel.make(.qwen3Small)
        var request = DataValuationRequest()
        request.validationFraction = fraction
        do {
            _ = try DataShapleyValuator.pruneMACaQBatches(
                [[1, 2], [3, 4], [5, 6]], model: model, request: request)
            Issue.record("Invalid split was accepted")
        } catch BasaltError.invalidRequestStructure(let details) {
            #expect(details.contains("validationFraction"))
        }
    }

    @Test("Reject malformed top-K data on either side before changing model state")
    func malformedTeacher() throws {
        let model = try TinyModel.make(.qwen3Small)
        let training = model.training
        let valid = PVTeacherBatch(tokens: [1, 2], topIDs: [2, 3], topLogprobs: [-1, -1], seqLen: 2, topK: 1)
        var overflow = valid
        overflow.topK = .max
        var missing = valid
        missing.topIDs = []
        var invalidID = valid
        invalidID.topIDs[0] = -1
        var invalidProbability = valid
        invalidProbability.topLogprobs[0] = .nan
        for bad in [overflow, missing, invalidID, invalidProbability] {
            for inTrain in [true, false] {
                do {
                    _ = try DataShapleyValuator.pruneQATBatches(
                        [inTrain ? bad : valid], validationBatches: [valid, inTrain ? valid : bad],
                        model: model, request: DataValuationRequest())
                    Issue.record("Invalid top-K data was accepted")
                } catch BasaltError.invalidRequestStructure(let details) {
                    #expect(details.contains("teacher batch"))
                }
                #expect(model.training == training)
            }
        }
    }

    @Test("An absent teacher distribution still uses token cross-entropy")
    func tokensOnly() throws {
        let model = try TinyModel.make(.qwen3Small)
        let batch = PVTeacherBatch(tokens: [1, 2, 3, 4], topIDs: [], topLogprobs: [], seqLen: 4, topK: 0)
        let (_, report) = try DataShapleyValuator.pruneQATBatches(
            [batch], validationBatches: [batch, batch], model: model, request: DataValuationRequest())
        #expect(report.zeroNormSteps == 0)
    }
}
