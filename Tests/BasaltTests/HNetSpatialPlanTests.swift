import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("H-Net frozen plan replay and ratio loss (#1631)", .serialized)
struct HNetSpatialPlanTests {
    private static let grid = HNetSpatialTopology.grid2D(height: 1, width: 2)

    private static let validIndices: [Int32] = [0, 0, 0, 1]

    private static func plan(
        batch: Int = 2,
        counts: [Int] = [1, 2],
        selected: [Int32] = validIndices,
        map: [Int32] = validIndices
    ) -> HNetSpatialSelectionPlan {
        HNetSpatialSelectionPlan(
            topology: grid, batchSize: batch, maxSelected: 2, perBatchCounts: counts,
            paddedSelectedIndices: selected, tokenToChunkIndex: map)
    }

    @Test func rejectsInconsistentRowsBeforeGather() throws {
        let input = MLXArray.ones([2, 1, 2, 2])
        let router = HNetSpatialRoutingModule(config: HNetSpatialConfig(dModel: 2))
        let routing = try router(input)
        let layer = HNetSpatialChunkLayer()
        let cases = [
            Self.plan(batch: 1), Self.plan(counts: [-1, 2]), Self.plan(counts: [1, 3]),
            Self.plan(counts: [1, 1]), Self.plan(counts: [1]), Self.plan(map: [0, 1, 0, 1]),
            Self.plan(map: [0, 0, 1, 0]), Self.plan(map: [0, -1, 0, 1]), Self.plan(map: [0]),
            Self.plan(map: [0, 0, 0, 0]), Self.plan(selected: [0, 0, 1, 0]), Self.plan(selected: [0]),
            Self.plan(selected: [0, 1, 0, 1]), Self.plan(selected: [0, 0, 0, 2])
        ]
        for plan in cases {
            #expect(throws: BasaltError.self) {
                _ = try layer.applyPlan(input, routing: routing, plan: plan)
            }
        }
        let frozen = try layer.applyPlan(input, routing: routing, plan: Self.plan())
        #expect(frozen.perBatchCounts == [1, 2])
    }

    @Test func paddingCannotBecomeAToken() throws {
        let input = MLXArray.ones([2, 1, 2, 2])
        let router = HNetSpatialRoutingModule(config: HNetSpatialConfig(dModel: 2))
        let routing = try router(input)
        let outputs = MLXArray.ones([2, 2, 2])
        let layer = HNetSpatialDeChunkLayer(dModel: 2)
        for count in [0, 1] {
            let forged = HNetSpatialChunkedSequence(
                topology: Self.grid, selectedHidden: outputs, selectedProbabilities: MLXArray.ones([2, 2]),
                tokenToChunkIndex: MLXArray([Int32(0), 1, 0, 1]).reshaped(2, 2),
                selectedCount: 2, perBatchCounts: [count, 2])
            #expect(throws: BasaltError.self) {
                _ = try layer(chunkOutputs: outputs, chunked: forged, routing: routing, residual: input)
            }
        }
    }

    @Test func rejectsIntegerProbabilitiesAtEveryChunkBoundary() throws {
        let input = MLXArray.ones([2, 1, 2, 2])
        let stage = try HNetSpatialStage(config: HNetSpatialConfig(dModel: 2))
        let out = try stage.forward(input, selectionPlan: Self.plan())
        let routing = out.routing
        let invalid = HNetSpatialRoutingOutput(
            topology: routing.topology, boundaryProbabilities: routing.boundaryProbabilities.asType(.int32),
            hardMask: routing.hardMask, ratioLoss: routing.ratioLoss, boundaryFraction: routing.boundaryFraction,
            axisLosses: routing.axisLosses)
        let layer = HNetSpatialChunkLayer()
        #expect(throws: BasaltError.self) { _ = try layer(input, routing: invalid) }
        #expect(throws: BasaltError.self) { _ = try layer.applyPlan(input, routing: invalid, plan: Self.plan()) }
        #expect(throws: BasaltError.self) {
            _ = try stage.dechunk(chunkOutputs: out.chunked.selectedHidden, chunked: out.chunked,
                                  routing: invalid, residual: input)
        }
    }

    @Test func replayChecksTopologyBeforeEncoding() throws {
        let stage = try HNetSpatialStage(config: HNetSpatialConfig(dModel: 2))
        let input = MLXArray.ones([2, 1, 2, 2])
        #expect(throws: BasaltError.self) {
            _ = try stage.forward(input.reshaped(2, 2, 1, 2), selectionPlan: Self.plan())
        }
        #expect(throws: BasaltError.self) {
            _ = try stage.forward(input, selectionPlan: Self.plan(batch: 1))
        }
    }

    @Test func replayPreservesMixedEmptyRows() throws {
        let input = MLXArray.ones([2, 1, 2, 2])
        let stage = try HNetSpatialStage(config: HNetSpatialConfig(dModel: 2))
        for mask in [[false, false, true, true], [false, true, true, false], Array(repeating: false, count: 4)] {
            let plan = try HNetSpatialCore.buildSelectionPlan(hardMask: mask, batchSize: 2, topology: Self.grid)
            let out = try stage.forward(input, selectionPlan: plan)
            #expect(out.chunked.perBatchCounts == plan.perBatchCounts)
            #expect(out.chunked.tokenToChunkIndex.asArray(Int32.self) == plan.tokenToChunkIndex)
            let restored = try stage.dechunk(chunkOutputs: out.chunked.selectedHidden, chunked: out.chunked,
                                             routing: out.routing, residual: input)
            let finite = restored.asArray(Float.self).allSatisfy(\.isFinite)
            #expect(finite)
        }
    }

    @Test func validVideoReplayMatchesStage() throws {
        let stage = try HNetSpatialStage(config: HNetSpatialConfig(dModel: 2, axisOrder: .raster))
        let input = MLXArray([Float(1), 0, 0, 1, -1, 0, 0, -1]).reshaped(1, 2, 1, 2, 2)
        let plan = try stage.selectionPlan(for: input)
        let direct = try stage(input)
        let replay = try stage.forward(input, selectionPlan: plan)
        #expect(direct.chunked.tokenToChunkIndex.asArray(Int32.self) == replay.chunked.tokenToChunkIndex.asArray(Int32.self))
        #expect(MLX.abs(direct.output - replay.output).max().item(Float.self) < 1e-6)
    }

    @Test(arguments: [Double(1).nextUp, 1.00000001, 1.0000001, 4.0, 1e28])
    func nearOneLossMatchesDoubleReference(ratio: Double) {
        for p in [0.5, 1.0] {
            let expected = HNetSpatialCore.ratioLoss(boundaryFraction: p, meanProbability: p, targetRatio: ratio)
            let probability = MLXArray(Float(p))
            let loss = HNetRoutingModule.computeRatioLossTensor(
                boundaryFraction: probability, meanProbability: probability, targetRatio: ratio)
            let actual = Double(loss.item(Float.self))
            #expect(actual.isFinite && abs(actual / expected - 1) < 1e-6)
        }
    }

    @Test func malformedDimensionsCannotOverflowBeforeValidation() throws {
        for dim in [Int.max, Int.min] {
            let input = Data("{\"d_model\":[\(dim), 32]}".utf8)
            let config = try JSONDecoder().decode(HNetConfiguration.self, from: input)
            #expect(throws: BasaltError.self) { _ = try config.validated() }
        }
        let config = HNetConfiguration(stages: Int.max)
        #expect(config.decoderLayout(at: 0).isEmpty)
    }

    @Test func rejectsOverflowingFloatParameters() {
        var sequence = HNetConfiguration()
        sequence.targetRatios = [1e40]
        #expect(throws: BasaltError.self) { _ = try sequence.validated() }
        for config in [
            HNetSpatialConfig(dModel: 4, targetSpatialRatio: 1e40),
            HNetSpatialConfig(dModel: 4, targetTemporalRatio: 1e40),
            HNetSpatialConfig(dModel: 4, targetSpatialRatio: 1e24, targetTemporalRatio: 1e24, axisOrder: .raster),
            HNetSpatialConfig(dModel: 4, ratioLossWeight: 1e40)
        ] {
            #expect(throws: BasaltError.self) { _ = try config.validated() }
        }
    }
}

extension HNetSpatialPlanTests {
    @Test(arguments: [false, true])
    func frozenBoundariesDriveEMAAcrossRaggedRows(video: Bool) throws {
        let grid: HNetSpatialTopology = video ? .grid3D(frames: 2, height: 1, width: 2) : .grid2D(height: 1, width: 4)
        let shape = video ? [2, 2, 1, 2, 2] : [2, 1, 4, 2]
        let input = MLXArray.zeros(shape)
        let plan = try HNetSpatialCore.buildSelectionPlan(
            hardMask: [true, false, false, true, false, true, false, false], batchSize: 2, topology: grid
        )
        let zero = MLXArray(Float(0))
        let p = MLXArray([Float(0.75), 0.9, 0.25, 0.625, 0.8, 0.5, 0.1, 0.3]).reshaped(2, 4)
        let routing = HNetSpatialRoutingOutput(
            topology: grid, boundaryProbabilities: p, hardMask: p .>= Float(0.5), ratioLoss: zero,
            boundaryFraction: zero, axisLosses: .init(spatial: zero, temporal: zero)
        )
        let chunks = try HNetSpatialChunkLayer().applyPlan(input, routing: routing, plan: plan)
        let values = MLXArray([Float(8), -4, 2, 8, 3, -6, .nan, .infinity]).reshaped(2, 2, 2)
        let result = try HNetSpatialDeChunkLayer(dModel: 2)(
            chunkOutputs: values, chunked: chunks, routing: routing, residual: input
        )
        let expected: [Float] = [6, -3, 6, -3, 6, -3, 3.5, 3.875, 0, 0, 1.5, -3, 1.5, -3, 1.5, -3]
        #expect(result.shape == shape)
        #expect(result.asArray(Float.self) == expected)
    }

    @Test func emptyReplayPreservesEMA() {
        let map = MLXArray.zeros([2, 0], dtype: .int32)
        let empty = HNetBoundaryEMA.apply(
            selected: MLXArray.zeros([2, 0, 1], dtype: .float16),
            probabilities: MLXArray.zeros([2, 0], dtype: .float32),
            boundaries: HNetBoundaryEMA.boundaries(map), initial: MLXArray([Float(2), -4]).reshaped(2, 1, 1)
        )
        #expect(empty.upsampled.shape == [2, 0, 1] && empty.upsampled.dtype == .float32)
        #expect(empty.finalEMA.asArray(Float.self) == [2, -4])
    }

    @Test func boundaryGradientRetainsTheStraightThroughPath() {
        let selected = MLXArray([Float(8), .nan, 2]).reshaped(1, 3, 1)
        let p = MLXArray([Float(0.75), 0.25, 0.625]).reshaped(1, 3)
        let derivatives = MLX.grad({ (arguments: [MLXArray]) -> [MLXArray] in
            let active = arguments[1] .>= Float(0.5)
            let result = HNetBoundaryEMA.apply(selected: arguments[0], probabilities: arguments[1], boundaries: active)
            return [result.upsampled.sum()]
        }, argumentNumbers: [0, 1])([selected, p])
        #expect(derivatives[0].asArray(Float.self) == [1.78125, 0, 0.625])
        #expect(derivatives[1].asArray(Float.self) == [25, -6, -0.5])
    }
}
