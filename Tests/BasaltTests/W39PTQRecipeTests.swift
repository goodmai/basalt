import BasaltCore
@testable import BasaltInference
import Testing

@Suite("Bounded PTQ host solvers")
struct W39PTQRecipeTests {
    private static func matrix(_ rows: Int, _ cols: Int) -> [Float] {
        var values = (0 ..< rows * cols).map { Float(($0 &* 773 % 337) - 168) / 64 }
        for i in stride(from: 0, to: values.count, by: 97) { values[i] = -9 }
        return values
    }

    @Test(arguments: [QuantizationRecipe.autoRound, .omniQuant, .spinQuant])
    func tilesReassembleExactSerialWeights(_ recipe: QuantizationRecipe) async throws {
        let rows = recipe == .spinQuant ? 9 : 257
        let cols = recipe == .spinQuant ? 96 : 131
        let params = PTQGroupParams(bits: 4, groupSize: 64, iterations: 24)
        let values = Self.matrix(rows, cols)
        let expected = try PTQWeightPreprocessor.process(values, rows: rows, cols: cols, recipe: recipe, params: params)
        let plan = try PTQHostTiles(weights: values, rows: rows, cols: cols, recipe: recipe, params: params)
        #expect((1 ... 8).contains(plan.parallelism))
        let actual = try await plan.run()
        #expect(actual.count == expected.count)
        #expect(actual.elementsEqual(expected) { $0.bitPattern == $1.bitPattern })
    }

    @Test
    func cancelledBeforeFirstTile() async throws {
        let plan = try PTQHostTiles(
            weights: Self.matrix(513, 128), rows: 513, cols: 128, recipe: .autoRound,
            params: PTQGroupParams(bits: 4, groupSize: 64))
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await plan.run()
        }
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
    }

    @Test
    func invalidLayoutAndOversizedSquareThrowBeforeAllocation() {
        #expect(throws: BasaltError.self) {
            _ = try PTQHostTiles(weights: [0], rows: .max, cols: 3, recipe: .autoRound, params: PTQGroupParams())
        }
        #expect(throws: BasaltError.self) {
            _ = try PTQHostTiles(weights: [0], rows: 1, cols: 2, recipe: .omniQuant, params: PTQGroupParams())
        }
        #expect(throws: BasaltError.self) {
            _ = try SpinQuantRecipeCore.skewSymmetricMatrix(dim: 1 << 30, seed: 1)
        }
    }

    @Test
    func autoRoundKeepsFirstCandidateAndZeroCalibrationTies() throws {
        let weights = Self.matrix(3, 83)
        let first = try AutoRoundRecipeCore.optimize(
            weights: weights, rows: 3, cols: 83, params: PTQGroupParams(iterations: 0))
        let next = try AutoRoundRecipeCore.optimize(
            weights: weights, rows: 3, cols: 83, params: PTQGroupParams(iterations: 1))
        let ties = try AutoRoundRecipeCore.optimize(
            weights: weights, rows: 3, cols: 83, params: PTQGroupParams(iterations: 24),
            calibrationInputs: [Float](repeating: 0, count: 166))
        #expect(first == next)
        #expect(first == ties)
    }
}
