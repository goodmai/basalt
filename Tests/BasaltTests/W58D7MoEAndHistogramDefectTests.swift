import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("W58D7MoEAndHistogramDefectTests — MoEExpertGrafter Donor Validation and SoftDisable Histogram Guards", .serialized)
struct W58D7MoEAndHistogramDefectTests {
    @Test("MoEExpertGrafter rejects malformed second donor bias, unsupported dtype, and non-finite scaleMatched inputs without mutating .qwen3Moe (DJ-3, DJ-10, DJ-13)")
    func moeExpertGrafterRejectsMalformedSecondBiasAndNonFiniteScaleMatched() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let beforeFP = ParameterFingerprint.capture(of: model)
        let prompt = MLXArray(TinyModel.tokens("donor bias guard parity").map(Int32.init)).expandedDimensions(axis: 0)
        let logitsBefore = model(prompt, cache: nil).asType(.float32)
        eval(logitsBefore)

        let rule = try TrainedScaleRule.qwen3Standard(topK: 2)
        let gateW = MLXArray.zeros([32, 64], dtype: .float32)
        let upW = MLXArray.zeros([32, 64], dtype: .float32)
        let downW = MLXArray.zeros([64, 32], dtype: .float32)
        let malformedSecondGateBias = [
            SwiGLUExpertBundle(domainName: "e_ok", gateWeight: gateW, upWeight: upW, downWeight: downW, biases: SwiGLUMLXBiases(gate: MLXArray.zeros([32], dtype: .float32))),
            SwiGLUExpertBundle(domainName: "e_bad", gateWeight: gateW, upWeight: upW, downWeight: downW, biases: SwiGLUMLXBiases(gate: MLXArray.zeros([31], dtype: .float32))),
        ]
        #expect(throws: BasaltError.self) {
            _ = try MoEExpertGrafter.graft(experts: malformedSecondGateBias, into: model, mode: .gateFPZeroForgetting(), trainedScaleRule: rule)
        }
        let malformedSecondDownBias = [
            SwiGLUExpertBundle(domainName: "e_ok", gateWeight: gateW, upWeight: upW, downWeight: downW, biases: SwiGLUMLXBiases(down: MLXArray.zeros([64], dtype: .float32))),
            SwiGLUExpertBundle(domainName: "e_bad", gateWeight: gateW, upWeight: upW, downWeight: downW, biases: SwiGLUMLXBiases(down: MLXArray.zeros([63], dtype: .float32))),
        ]
        #expect(throws: BasaltError.self) {
            _ = try MoEExpertGrafter.graft(experts: malformedSecondDownBias, into: model, mode: .gateFPZeroForgetting(), trainedScaleRule: rule)
        }
        let badDTypeBundle = [
            SwiGLUExpertBundle(domainName: "e_int", gateWeight: gateW, upWeight: upW, downWeight: downW, biases: SwiGLUMLXBiases(up: MLXArray.zeros([32], dtype: .int32))),
        ]
        #expect(throws: BasaltError.self) {
            _ = try MoEExpertGrafter.graft(experts: badDTypeBundle, into: model, mode: .gateFPZeroForgetting(), trainedScaleRule: rule)
        }
        let okBundle = [SwiGLUExpertBundle(domainName: "e_fin", gateWeight: gateW, upWeight: upW, downWeight: downW)]
        for badSup: Float in [.nan, .infinity, -.infinity] {
            #expect(throws: BasaltError.self) {
                _ = try MoEExpertGrafter.graft(
                    experts: okBundle,
                    into: model,
                    mode: .scaleMatched(donorRows: MLXArray.ones([1, 64], dtype: .float32), donorBias: nil, suppressionBias: badSup),
                    trainedScaleRule: rule
                )
            }
        }
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == beforeFP.aggregateHash)
        let logitsAfter = model(prompt, cache: nil).asType(.float32)
        let diff = MLX.max(MLX.abs(logitsAfter - logitsBefore))
        eval(diff)
        #expect(diff.item(Float.self) == 0.0)
    }

    @Test("MoEExpertGrafter eagerly converts CPU float64 donor weights, biases, and scaleMatched donorBias before stacking (DJ-3)")
    func moeExpertGrafterAcceptsFloat64DonorsAndRollsBack() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let beforeFP = ParameterFingerprint.capture(of: model)
        let rule = try TrainedScaleRule.qwen3Standard(topK: 2)
        let (f64Bundle, f64Rows, f64Bias) = Device.withDefaultDevice(.cpu) {
            let gW = MLXArray(Array(repeating: Double(0.01), count: 32 * 64), [32, 64])
            let uW = MLXArray(Array(repeating: Double(0.01), count: 32 * 64), [32, 64])
            let dW = MLXArray(Array(repeating: Double(0.01), count: 64 * 32), [64, 32])
            let gB = MLXArray(Array(repeating: Double(0.0), count: 32), [32])
            let uB = MLXArray(Array(repeating: Double(0.0), count: 32), [32])
            let dB = MLXArray(Array(repeating: Double(0.0), count: 64), [64])
            let rW = MLXArray(Array(repeating: Double(0.05), count: 64), [1, 64])
            let rB = MLXArray([Double(-1.0)], [1])
            eval(gW, uW, dW, gB, uB, dB, rW, rB)
            let bundle = SwiGLUExpertBundle(
                domainName: "f64_expert",
                gateWeight: gW,
                upWeight: uW,
                downWeight: dW,
                biases: SwiGLUMLXBiases(gate: gB, up: uB, down: dB)
            )
            return (bundle, rW, rB)
        }
        let handle = try MoEExpertGrafter.graft(
            experts: [f64Bundle],
            into: model,
            mode: .scaleMatched(donorRows: f64Rows, donorBias: f64Bias, suppressionBias: -1.0),
            trainedScaleRule: rule
        )
        #expect(handle.manifest.totalExpertCount == 9)
        try handle.rollback(in: model)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == beforeFP.aggregateHash)
    }

    @Test("ExpertUtilizationHistogram and SoftDisableRoutingMath reject short counts, negative counts, and Int.max overflow without trapping (DJ-5, DJ-10)")
    func histogramValidationRejectsShortNegativeAndOverflowCounts() throws {
        let valid = ExpertUtilizationHistogram(
            layerIndex: 0,
            numExperts: 4,
            tokenCount: 10,
            selectionCounts: [5, 5, 0, 0],
            selectionFrequencies: [0.5, 0.5, 0.0, 0.0],
            meanGateWeights: [0.5, 0.5, 0.0, 0.0]
        )
        let malformedCases = [
            ExpertUtilizationHistogram(layerIndex: 0, numExperts: 4, tokenCount: 10, selectionCounts: [5, 5], selectionFrequencies: [], meanGateWeights: []),
            ExpertUtilizationHistogram(layerIndex: 0, numExperts: 4, tokenCount: 10, selectionCounts: [5, -1, 0, 0], selectionFrequencies: [], meanGateWeights: []),
            ExpertUtilizationHistogram(layerIndex: 0, numExperts: 4, tokenCount: 10, selectionCounts: [Int.max, 1, 0, 0], selectionFrequencies: [], meanGateWeights: []),
        ]
        let policy = CollapseGuardPolicy(failClosedOnError: true)
        for bad in malformedCases {
            #expect(bad.normalizedEntropy.isNaN)
            #expect(throws: SoftDisableError.self) {
                _ = try SoftDisableRoutingMath.computeHistogramKL(before: valid, after: bad)
            }
            #expect(throws: SoftDisableError.self) {
                _ = try SoftDisableRoutingMath.computeHistogramKL(before: bad, after: valid)
            }
            let afterBad = SoftDisableRoutingMath.evaluateCollapseGuard(
                policy: policy,
                input: CollapseGuardInput(beforeHistograms: [0: valid], afterHistograms: [0: bad], retainedKL: 0.05, baselinePerplexity: 10.0, overlayPerplexity: 10.1)
            )
            #expect(!afterBad.passed && afterBad.minObservedEntropyRatio.isNaN)
            let beforeBad = SoftDisableRoutingMath.evaluateCollapseGuard(
                policy: policy,
                input: CollapseGuardInput(beforeHistograms: [0: bad], afterHistograms: [0: valid], retainedKL: 0.05, baselinePerplexity: 10.0, overlayPerplexity: 10.1)
            )
            #expect(!beforeBad.passed && beforeBad.minObservedEntropyRatio.isNaN)
        }
    }
}
